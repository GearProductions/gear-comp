//! Simplified Chinese translations (English source text, Simplified Chinese text): the keys of fr_expr.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Add expression…", "添加表达式…"),
    ("Edit expression…", "编辑表达式…"),
    ("Remove expression", "移除表达式"),
    ("Right-click: add, edit or remove an expression", "右键单击：添加、编辑或移除表达式"),
    ("Expression", "表达式"),
    ("= {} at frame {}", "= {}（第 {} 帧）"),
    ("One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone.", "单个表达式，可使用 Expression 节点的运算符和函数。可读取 frame、fps、time（frame / fps）、curve（此参数的关键帧）、pi、e，以及以“节点.参数”形式引用的其他参数：Transform1.translate.x、Grade1.white[0]、Merge1.params[0]；此节点自身的参数只需写名称。"),
    ("This setting in other expressions:", "在其他表达式中引用此参数的有："),
    ("{} (expression)", "{}（表达式）"),
    ("cycle: these expressions read each other ({})", "循环：这些表达式相互引用（{}）"),
    ("the result is not a number (division by zero?)", "结果不是数字（除以零？）"),
    ("no setting “{}”", "没有参数“{}”"),
    ("no setting “{}” (this node only has params[0] to params[15])", "没有参数“{}”（此节点只有 params[0] 到 params[15]）"),
    ("“{}” holds several values: name one, e.g. “{}.x” or “{}[0]”", "“{}”包含多个值：请指定其中一个，例如“{}.x”或“{}[0]”"),
    ("“{}” is not a number", "“{}”不是数字"),
    ("unknown name “{}”: no node “{}”, nor a setting of this node", "未知名称“{}”：没有名为“{}”的节点，也不是此节点的参数"),
    ("unknown name “{}” ({})", "未知名称“{}”（{}）"),
    ("empty expression", "表达式为空"),
    ("end of expression expected (a single expression, without “name =”)", "应为表达式结尾（只能是单个表达式，不能带“名称 =”）"),
    ("it reads itself through other expressions (cycle), or a setting whose expression fails", "它通过其他表达式引用自身（循环），或引用了表达式出错的参数"),
];
