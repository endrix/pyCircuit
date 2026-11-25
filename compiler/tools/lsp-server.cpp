// pycircuit-lsp-server: MLIR's language server for pyCircuit IR, plus the
// `mlir/regionBlockTree` request that the MLIR viewer draws a document from.
//
// MlirLspServerMain offers no hook for a request of its own, so the process
// runs it as a child (`--pycircuit-lsp-inner`) and stands between it and the
// client. It answers `mlir/regionBlockTree` itself, adds the capability to the
// initialize response, and forwards every other message unchanged. The tree
// is dialect-neutral: everything in it comes from the parsed IR and MLIR's own
// interfaces, never from an operation's name.

#include "pycircuit/Dialect/ACIR/ACIRDialect.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/AsmParser/AsmParserState.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Tools/mlir-lsp-server/MlirLspServerMain.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/LSP/Protocol.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

#include <cerrno>
#include <csignal>
#include <map>
#include <optional>
#include <poll.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char **environ;

using namespace mlir;
namespace json = llvm::json;

namespace {

constexpr llvm::StringLiteral kInnerFlag = "--pycircuit-lsp-inner";

DialectRegistry dialects() {
  DialectRegistry registry;
  registry.insert<acir::ac::ACIRDialect, arith::ArithDialect,
                  func::FuncDialect, scf::SCFDialect>();
  return registry;
}

// -- Framing ------------------------------------------------------------------

bool writeAll(int fd, llvm::StringRef data) {
  while (!data.empty()) {
    ssize_t written = ::write(fd, data.data(), data.size());
    if (written < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    data = data.drop_front(static_cast<size_t>(written));
  }
  return true;
}

bool writeMessage(int fd, llvm::StringRef body) {
  return writeAll(fd, "Content-Length: " + std::to_string(body.size()) +
                          "\r\n\r\n") &&
         writeAll(fd, body);
}

bool writeJson(int fd, const json::Value &value) {
  std::string body;
  llvm::raw_string_ostream os(body);
  os << value;
  return writeMessage(fd, llvm::StringRef(body));
}

/// Reads Content-Length framed messages from one descriptor. One read may
/// bring in several messages, so after poll() wakes the loop it drains every
/// complete message already buffered before waiting again.
class MessageReader {
public:
  explicit MessageReader(int fd) : fd(fd) {}

  /// The next message; nullopt at end of input.
  std::optional<std::string> next() {
    while (true) {
      if (auto found = complete()) {
        std::string body = buffer.substr(found->first, found->second);
        buffer.erase(0, found->first + found->second);
        return body;
      }
      char chunk[8192];
      ssize_t n = ::read(fd, chunk, sizeof(chunk));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        return std::nullopt;
      buffer.append(chunk, static_cast<size_t>(n));
    }
  }

  bool buffered() const { return complete().has_value(); }

private:
  /// Where the next whole message's body starts, and its length.
  std::optional<std::pair<size_t, size_t>> complete() const {
    size_t headerEnd = buffer.find("\r\n\r\n");
    if (headerEnd == std::string::npos)
      return std::nullopt;
    size_t length = 0;
    llvm::SmallVector<llvm::StringRef> lines;
    llvm::StringRef(buffer.data(), headerEnd).split(lines, "\r\n");
    for (llvm::StringRef line : lines) {
      auto [key, value] = line.split(':');
      if (key.trim().equals_insensitive("Content-Length"))
        value.trim().getAsInteger(10, length);
    }
    size_t bodyStart = headerEnd + 4;
    if (buffer.size() < bodyStart + length)
      return std::nullopt;
    return std::make_pair(bodyStart, length);
  }

  int fd;
  std::string buffer;
};

// -- The region/block tree ----------------------------------------------------

json::Value position(llvm::SourceMgr &sources, llvm::SMLoc loc) {
  return llvm::lsp::toJSON(llvm::lsp::Position(sources, loc));
}

json::Value range(llvm::SourceMgr &sources, llvm::SMLoc start,
                  llvm::SMLoc end) {
  return json::Object{{"start", position(sources, start)},
                      {"end", position(sources, end)}};
}

/// The first file location an operation's location carries.
std::optional<FileLineColLoc> fileLocation(Location loc) {
  std::optional<FileLineColLoc> found;
  loc->walk([&](Location inner) {
    if (auto file = dyn_cast<FileLineColLoc>(inner)) {
      found = file;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

/// The `mlir/regionBlockTree` response (protocol version 1) for one document.
/// Every string comes from the local context or buffer, so each is copied
/// (`.str()`): a json::Value built from a StringRef does not own it.
class TreeBuilder {
public:
  TreeBuilder(DialectRegistry &registry, llvm::StringRef uri,
              llvm::StringRef text)
      : context(registry), uri(uri), text(text) {
    context.loadAllAvailableDialects();
    context.allowUnregisteredDialects();
  }

  llvm::Expected<json::Object> build() {
    sources.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(text, uri),
                               llvm::SMLoc());
    // Locations point into the parsed copy, so every slice is taken from it.
    text = sources.getMemoryBuffer(sources.getMainFileID())->getBuffer();
    std::string diagnostics;
    llvm::raw_string_ostream diagnosticStream(diagnostics);
    SourceMgrDiagnosticHandler handler(sources, &context, diagnosticStream);
    // The wrapper block holds the document's top-level operations and belongs
    // to no operation in it. The tree is structure only, so the IR is not
    // verified: a document that does not verify still draws.
    OwningOpRef<ModuleOp> wrapper(ModuleOp::create(UnknownLoc::get(&context)));
    ParserConfig config(&context, /*verifyAfterParse=*/false);
    if (failed(parseAsmSourceFile(sources, wrapper->getBody(), config, &state)))
      return llvm::createStringError(
          llvm::inconvertibleErrorCode(),
          diagnostics.empty() ? "cannot parse the document" : diagnostics);

    number();
    llvm::SMLoc begin = llvm::SMLoc::getFromPointer(text.begin());
    llvm::SMLoc end = llvm::SMLoc::getFromPointer(text.end());
    json::Array operations, regions, blocks;
    regions.push_back(json::Object{{"id", 0},
                                   {"parentOperationId", nullptr},
                                   {"index", 0},
                                   {"range", range(sources, begin, end)},
                                   {"blockIds", json::Array{0}}});
    blocks.push_back(json::Object{{"id", 0},
                                  {"parentRegionId", 0},
                                  {"index", 0},
                                  {"label", "<top>"},
                                  {"range", range(sources, begin, end)}});
    for (const AsmParserState::OperationDefinition &definition :
         state.getOpDefs()) {
      operations.push_back(operation(definition));
      for (auto [index, region] :
           llvm::enumerate(definition.op->getRegions()))
        regions.push_back(this->region(definition, region, index));
    }
    for (Block *block : blockOrder)
      blocks.push_back(this->block(block));
    return json::Object{{"protocolVersion", 1},
                        {"document", json::Object{{"uri", uri.str()}}},
                        {"operations", std::move(operations)},
                        {"regions", std::move(regions)},
                        {"blocks", std::move(blocks)}};
  }

private:
  /// Ordinal ids in parse order; 0 is the synthetic top region and block.
  void number() {
    int64_t operations = 0, regions = 0, blocks = 0;
    for (const AsmParserState::OperationDefinition &definition :
         state.getOpDefs()) {
      opIds[definition.op] = ++operations;
      for (Region &region : definition.op->getRegions()) {
        regionIds[&region] = ++regions;
        for (Block &block : region) {
          blockIds[&block] = ++blocks;
          blockOrder.push_back(&block);
        }
      }
    }
  }

  json::Value parentId(Operation *op) {
    auto found = opIds.find(op->getParentOp());
    return found == opIds.end() ? json::Value(nullptr)
                                : json::Value(found->second);
  }

  /// The name a value was written with at its definition: `%x`, `%x#1` for
  /// one result of a group, or a block argument's `%arg`.
  std::optional<std::string> name(Value value) {
    auto slice = [&](llvm::SMRange loc) -> std::optional<std::string> {
      if (!loc.isValid() || loc.Start.getPointer() < text.begin() ||
          loc.End.getPointer() > text.end())
        return std::nullopt;
      llvm::StringRef written(loc.Start.getPointer(),
                              loc.End.getPointer() - loc.Start.getPointer());
      if (!written.starts_with("%"))
        return std::nullopt;
      return written.str();
    };
    if (auto result = dyn_cast<OpResult>(value)) {
      Operation *owner = result.getOwner();
      const auto *definition = state.getOpDef(owner);
      if (!definition)
        return std::nullopt;
      unsigned number = result.getResultNumber();
      const AsmParserState::OperationDefinition::ResultGroupDefinition
          *group = nullptr;
      unsigned groupEnd = owner->getNumResults();
      for (const auto &candidate : definition->resultGroups) {
        if (candidate.startIndex <= number)
          group = &candidate;
        else
          groupEnd = std::min(groupEnd, candidate.startIndex);
      }
      if (!group)
        return std::nullopt;
      auto written = slice(group->definition.loc);
      if (written && groupEnd - group->startIndex > 1)
        *written += "#" + std::to_string(number - group->startIndex);
      return written;
    }
    auto argument = cast<BlockArgument>(value);
    const auto *definition = state.getBlockDef(argument.getOwner());
    if (!definition || argument.getArgNumber() >= definition->arguments.size())
      return std::nullopt;
    return slice(definition->arguments[argument.getArgNumber()].loc);
  }

  /// Names and types of a value list, or nothing when a name is missing: a
  /// partial list cannot be aligned with the values.
  template <typename Values>
  void values(json::Object &out, llvm::StringRef names, llvm::StringRef types,
              Values &&list) {
    json::Array nameList, typeList;
    for (Value value : list) {
      auto written = name(value);
      if (!written)
        return;
      nameList.push_back(std::move(*written));
      typeList.push_back(print(value.getType()));
    }
    out[names] = std::move(nameList);
    out[types] = std::move(typeList);
  }

  std::string print(Type type) {
    auto [found, inserted] = typeText.try_emplace(type);
    if (inserted) {
      llvm::raw_string_ostream os(found->second);
      type.print(os);
    }
    return found->second;
  }

  json::Object operation(const AsmParserState::OperationDefinition &definition) {
    Operation *op = definition.op;
    json::Object out{
        {"id", opIds.lookup(op)},
        {"name", op->getName().getStringRef().str()},
        {"dialect", op->getName().getDialectNamespace().str()},
        {"range",
         range(sources, definition.scopeLoc.Start, definition.scopeLoc.End)},
        {"parentOperationId", parentId(op)},
        {"parentBlockId", blockIds.lookup(op->getBlock())},
        {"regionCount", static_cast<int64_t>(op->getNumRegions())},
    };
    json::Array regions;
    for (Region &region : op->getRegions())
      regions.push_back(regionIds.lookup(&region));
    out["regionIds"] = std::move(regions);
    if (auto symbol = op->getAttrOfType<StringAttr>(
            SymbolTable::getSymbolAttrName()))
      out["symbolName"] = symbol.getValue().str();
    values(out, "operandNames", "operandTypes", op->getOperands());
    values(out, "resultNames", "resultTypes", op->getResults());
    terminator(out, op);
    json::Array references = symbolReferences(op);
    if (!references.empty())
      out["symbolRefs"] = std::move(references);
    if (auto file = fileLocation(op->getLoc()))
      out["sourceLocation"] =
          json::Object{{"file", file->getFilename().str()},
                       {"line", static_cast<int64_t>(file->getLine())},
                       {"column", static_cast<int64_t>(file->getColumn())}};
    return out;
  }

  /// A region terminator, and which of its operands become the enclosing
  /// operation's results.
  void terminator(json::Object &out, Operation *op) {
    if (!op->hasTrait<OpTrait::IsTerminator>())
      return;
    out["isTerminator"] = true;
    Operation *parent = op->getParentOp();
    unsigned results = parent ? parent->getNumResults() : 0;
    unsigned operands = op->getNumOperands();
    if (results == 0 || operands == 0)
      return;
    llvm::SmallVector<int64_t> yields(operands, -1);
    bool forwarded = false;
    if (auto branch = dyn_cast<RegionBranchTerminatorOpInterface>(op)) {
      llvm::SmallVector<Attribute> constants(operands, nullptr);
      llvm::SmallVector<RegionSuccessor> successors;
      branch.getSuccessorRegions(constants, successors);
      for (RegionSuccessor &successor : successors) {
        if (!successor.isParent())
          continue;
        OperandRange passed = branch.getMutableSuccessorOperands(successor);
        unsigned first = passed.getBeginOperandIndex();
        for (unsigned k = 0; k < passed.size() && k < results; ++k) {
          if (first + k < operands) {
            yields[first + k] = k;
            forwarded = true;
          }
        }
      }
    }
    if (!forwarded && operands == results) {
      for (unsigned i = 0; i < operands; ++i)
        yields[i] = i;
      forwarded = true;
    }
    if (forwarded)
      out["yieldsParentResults"] = json::Array(yields);
  }

  /// The operation a reference names, looked up in each enclosing symbol
  /// table from the nearest outwards: a dialect may name a symbol from an
  /// outer table (`@unit.Module::@method` inside `unit.Module`).
  static Operation *resolve(Operation *op, SymbolRefAttr symbol) {
    for (Operation *table = SymbolTable::getNearestSymbolTable(op); table;
         table = table->getParentOp()
                     ? SymbolTable::getNearestSymbolTable(table->getParentOp())
                     : nullptr)
      if (Operation *found = SymbolTable::lookupSymbolIn(table, symbol))
        return found;
    return nullptr;
  }

  /// The symbols an operation names: a call's callee, then every symbol
  /// reference attribute. An unresolved one is still reported, without a
  /// target, so a viewer can draw it dangling.
  json::Array symbolReferences(Operation *op) {
    json::Array out;
    auto add = [&](SymbolRefAttr symbol, llvm::StringRef kind,
                   llvm::StringRef attribute) {
      json::Object reference{{"name", symbol.getLeafReference().str()},
                             {"kind", kind.str()},
                             {"attribute", attribute.str()}};
      if (Operation *target = resolve(op, symbol))
        if (opIds.count(target))
          reference["targetOperationId"] = opIds.lookup(target);
      out.push_back(std::move(reference));
    };
    if (auto call = dyn_cast<CallOpInterface>(op))
      if (auto callee =
              dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee())) {
        add(callee, "invokes", "callee");
        return out;
      }
    for (NamedAttribute attribute : op->getAttrs())
      if (auto symbol = dyn_cast<SymbolRefAttr>(attribute.getValue()))
        add(symbol, "references", attribute.getName().getValue());
    return out;
  }

  json::Object region(const AsmParserState::OperationDefinition &definition,
                      Region &region, size_t index) {
    Operation *op = definition.op;
    json::Object out{
        {"id", regionIds.lookup(&region)},
        {"parentOperationId", opIds.lookup(op)},
        {"index", static_cast<int64_t>(index)},
        {"range",
         range(sources, definition.scopeLoc.Start, definition.scopeLoc.End)},
    };
    // A graph region holds a set of operations, not a sequence; absent means
    // MLIR's default, SSACFG.
    if (auto kind = dyn_cast<RegionKindInterface>(op))
      if (kind.getRegionKind(index) == RegionKind::Graph)
        out["regionKind"] = "graph";
    json::Array blocks;
    for (Block &block : region)
      blocks.push_back(blockIds.lookup(&block));
    out["blockIds"] = std::move(blocks);
    return out;
  }

  json::Object block(Block *block) {
    Region *parent = block->getParent();
    size_t index = std::distance(parent->begin(), block->getIterator());
    llvm::SMLoc start, end;
    const auto *definition = state.getBlockDef(block);
    if (definition && definition->definition.loc.isValid())
      start = definition->definition.loc.Start;
    for (Operation &op : *block)
      if (const auto *operation = state.getOpDef(&op)) {
        if (!start.isValid())
          start = operation->scopeLoc.Start;
        end = operation->scopeLoc.End;
      }
    json::Object out{
        {"id", blockIds.lookup(block)},
        {"parentRegionId", regionIds.lookup(parent)},
        {"index", static_cast<int64_t>(index)},
        {"label", "^bb" + std::to_string(index)},
    };
    if (definition && definition->definition.loc.isValid()) {
      llvm::SMRange loc = definition->definition.loc;
      out["label"] = llvm::StringRef(loc.Start.getPointer(),
                                     loc.End.getPointer() - loc.Start.getPointer())
                         .str();
    }
    if (start.isValid())
      out["range"] = range(sources, start, end.isValid() ? end : start);
    json::Array arguments;
    for (BlockArgument argument : block->getArguments()) {
      json::Object entry{{"index", argument.getArgNumber()},
                         {"argumentIndex", argument.getArgNumber()},
                         {"type", print(argument.getType())}};
      if (auto written = name(argument))
        entry["name"] = std::move(*written);
      arguments.push_back(std::move(entry));
    }
    if (!arguments.empty())
      out["arguments"] = std::move(arguments);
    if (Operation *last = block->empty() ? nullptr : &block->back()) {
      json::Array successors;
      for (auto [index, successor] : llvm::enumerate(last->getSuccessors()))
        successors.push_back(json::Object{{"blockId", blockIds.lookup(successor)},
                                          {"label", std::to_string(index)}});
      if (!successors.empty())
        out["successors"] = std::move(successors);
    }
    return out;
  }

  MLIRContext context;
  llvm::StringRef uri;
  llvm::StringRef text;
  llvm::SourceMgr sources;
  AsmParserState state;
  llvm::DenseMap<Operation *, int64_t> opIds;
  llvm::DenseMap<Region *, int64_t> regionIds;
  llvm::DenseMap<Block *, int64_t> blockIds;
  std::vector<Block *> blockOrder;
  llvm::DenseMap<Type, std::string> typeText;
};

// -- The proxy ----------------------------------------------------------------

struct Child {
  pid_t pid = -1;
  int input = -1;  // the child's stdin
  int output = -1; // the child's stdout
};

std::optional<Child> spawnInner(int argc, char **argv) {
  int in[2], out[2];
  if (::pipe(in) != 0)
    return std::nullopt;
  if (::pipe(out) != 0) {
    ::close(in[0]);
    ::close(in[1]);
    return std::nullopt;
  }
  std::string exe = llvm::sys::fs::getMainExecutable(
      argv[0], reinterpret_cast<void *>(&spawnInner));
  std::vector<std::string> arguments{exe, kInnerFlag.str()};
  for (int i = 1; i < argc; ++i)
    arguments.emplace_back(argv[i]);
  std::vector<char *> pointers;
  for (std::string &argument : arguments)
    pointers.push_back(argument.data());
  pointers.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, in[1]);
  posix_spawn_file_actions_addclose(&actions, out[0]);
  Child child;
  int failed = ::posix_spawn(&child.pid, exe.c_str(), &actions, nullptr,
                             pointers.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(in[0]);
  ::close(out[1]);
  if (failed) {
    ::close(in[1]);
    ::close(out[0]);
    return std::nullopt;
  }
  child.input = in[1];
  child.output = out[0];
  return child;
}

json::Value response(const json::Value &id, json::Value result) {
  return json::Object{{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}};
}

json::Value failure(const json::Value &id, int code, llvm::StringRef message) {
  return json::Object{
      {"jsonrpc", "2.0"},
      {"id", id},
      {"error", json::Object{{"code", code}, {"message", message.str()}}}};
}

std::string key(const json::Value &id) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << id;
  return out;
}

class Proxy {
public:
  Proxy(Child child) : child(child), client(STDIN_FILENO), server(child.output) {}

  int run() {
    // A child that has gone away must end the loop, not the process.
    ::signal(SIGPIPE, SIG_IGN);
    while (!done) {
      pollfd fds[2] = {{STDIN_FILENO, POLLIN, 0}, {child.output, POLLIN, 0}};
      if (::poll(fds, 2, -1) < 0) {
        if (errno == EINTR)
          continue;
        break;
      }
      if (fds[0].revents)
        do
          fromClient();
        while (!done && client.buffered());
      if (!done && fds[1].revents)
        do
          fromServer();
        while (!done && server.buffered());
    }
    ::close(child.input);
    ::close(child.output);
    int status = 0;
    ::waitpid(child.pid, &status, 0);
    return EXIT_SUCCESS;
  }

private:
  void fromClient() {
    std::optional<std::string> message = client.next();
    if (!message) {
      done = true;
      return;
    }
    llvm::Expected<json::Value> parsed = json::parse(*message);
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      writeMessage(child.input, *message);
      return;
    }
    json::Object *object = parsed->getAsObject();
    std::optional<llvm::StringRef> method =
        object ? object->getString("method") : std::nullopt;
    const json::Value *id = object ? object->get("id") : nullptr;
    json::Object *params = object ? object->getObject("params") : nullptr;
    if (method && params)
      track(*method, *params);
    if (method == "mlir/regionBlockTree" && id) {
      writeJson(STDOUT_FILENO, regionBlockTree(*id, params));
      return;
    }
    if (method == "initialize" && id)
      initialize = key(*id);
    writeMessage(child.input, *message);
    if (method == "exit")
      done = true;
  }

  void fromServer() {
    std::optional<std::string> message = server.next();
    if (!message) {
      done = true;
      return;
    }
    if (initialize) {
      llvm::Expected<json::Value> parsed = json::parse(*message);
      if (!parsed) {
        llvm::consumeError(parsed.takeError());
      } else if (json::Object *object = parsed->getAsObject()) {
        const json::Value *id = object->get("id");
        json::Object *result = object->getObject("result");
        if (id && result && key(*id) == *initialize) {
          advertise(*result);
          initialize.reset();
          writeJson(STDOUT_FILENO, *parsed);
          return;
        }
      }
    }
    writeMessage(STDOUT_FILENO, *message);
  }

  /// The open documents' text, for requests that name only a URI.
  void track(llvm::StringRef method, json::Object &params) {
    json::Object *document = params.getObject("textDocument");
    std::optional<llvm::StringRef> uri =
        document ? document->getString("uri") : std::nullopt;
    if (!uri)
      return;
    if (method == "textDocument/didOpen") {
      if (auto text = document->getString("text"))
        documents[uri->str()] = text->str();
    } else if (method == "textDocument/didClose") {
      documents.erase(uri->str());
    } else if (method == "textDocument/didChange") {
      auto found = documents.find(uri->str());
      json::Array *changes = params.getArray("contentChanges");
      if (found == documents.end() || !changes)
        return;
      std::vector<llvm::lsp::TextDocumentContentChangeEvent> events;
      for (json::Value &change : *changes) {
        llvm::lsp::TextDocumentContentChangeEvent event;
        json::Path::Root root;
        if (!llvm::lsp::fromJSON(change, event, root)) {
          documents.erase(found);
          return;
        }
        events.push_back(std::move(event));
      }
      if (failed(llvm::lsp::TextDocumentContentChangeEvent::applyTo(
              events, found->second)))
        documents.erase(found);
    }
  }

  json::Value regionBlockTree(const json::Value &id, json::Object *params) {
    std::optional<std::string> uri, text;
    if (params) {
      if (auto value = params->getString("uri"))
        uri = value->str();
      if (json::Object *document = params->getObject("textDocument"))
        if (auto value = document->getString("uri"))
          uri = value->str();
      if (auto value = params->getString("text"))
        text = value->str();
    }
    if (!uri)
      return failure(id, -32602, "expected {textDocument: {uri}}");
    if (!text) {
      auto found = documents.find(*uri);
      if (found != documents.end())
        text = found->second;
    }
    if (!text) {
      llvm::Expected<llvm::lsp::URIForFile> file =
          llvm::lsp::URIForFile::fromURI(*uri);
      if (!file)
        return failure(id, -32602, llvm::toString(file.takeError()));
      auto buffer = llvm::MemoryBuffer::getFile(file->file());
      if (!buffer)
        return failure(id, -32602, "cannot read " + file->file().str());
      text = (*buffer)->getBuffer().str();
    }
    llvm::Expected<json::Object> tree =
        TreeBuilder(registry, *uri, *text).build();
    if (!tree)
      return failure(id, -32603, llvm::toString(tree.takeError()));
    return response(id, std::move(*tree));
  }

  static void advertise(json::Object &result) {
    if (!result.getObject("capabilities"))
      result["capabilities"] = json::Object{};
    json::Object &capabilities = *result.getObject("capabilities");
    if (!capabilities.getObject("experimental"))
      capabilities["experimental"] = json::Object{};
    (*capabilities.getObject("experimental"))["mlir"] =
        json::Object{{"protocolVersion", 1},
                     {"maxProtocolVersion", 1},
                     {"protocolVersions", json::Array{1}},
                     {"regionBlockTree", true}};
  }

  DialectRegistry registry = dialects();
  Child child;
  MessageReader client;
  MessageReader server;
  std::optional<std::string> initialize;
  std::map<std::string, std::string> documents;
  bool done = false;
};

} // namespace

int main(int argc, char **argv) {
  // The inner server, and the modes that are not a client session (help,
  // version, lit tests' delimited input), run MLIR's server directly.
  std::vector<char *> arguments(argv, argv + argc);
  bool inner = llvm::any_of(llvm::drop_begin(arguments), [](char *arg) {
    llvm::StringRef text(arg);
    return text == kInnerFlag || text == "--help" || text == "--version" ||
           text.contains("lit-test") || text.contains("input-style");
  });
  if (inner) {
    llvm::erase_if(arguments, [](char *arg) { return kInnerFlag == arg; });
    DialectRegistry registry = dialects();
    return failed(MlirLspServerMain(static_cast<int>(arguments.size()),
                                    arguments.data(), registry));
  }
  std::optional<Child> child = spawnInner(argc, argv);
  if (!child) {
    llvm::errs() << "pycircuit-lsp-server: cannot start the language server\n";
    return EXIT_FAILURE;
  }
  return Proxy(*child).run();
}
