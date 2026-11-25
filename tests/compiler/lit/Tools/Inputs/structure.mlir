#value = #ac.static_expr<{kind = "literal", location = {path = "top.py", line = 1 : i64, column = 1 : i64, end_line = 1 : i64, end_column = 2 : i64}, origin = {site = {definition = @top, ast_path = []}, expansion = []}, value = {kind = "integer", value = #ac.math_int<165>}}>
#width = #ac.static_expr<{kind = "literal", location = {path = "top.py", line = 1 : i64, column = 1 : i64, end_line = 1 : i64, end_column = 2 : i64}, origin = {site = {definition = @top, ast_path = []}, expansion = []}, value = {kind = "integer", value = #ac.math_int<8>}}>
!byte = !ac.bits<#width>
module {
  "ac.module"() ({
    %value = "ac.bits.constant"() {value = #value} : () -> !byte loc("top.py":3:5)
    "ac.yield"(%value) : (!byte) -> ()
  }) {sym_name = "top", source_owner = {package = "", path = "top.py"}, parameters = [], type_parameters = [], function_type = () -> !byte, input_names = [], output_names = ["q"]} : () -> ()
  func.func private @inc(i8) -> i8
  func.func @twice(%a: i8) -> i8 {
    %once = func.call @inc(%a) : (i8) -> i8
    %twice = func.call @inc(%once) : (i8) -> i8
    return %twice : i8
  }
}
