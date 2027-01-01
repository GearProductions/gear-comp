//! Traditional Chinese translations (English source text, Traditional Chinese text): the keys of fr_expr.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Add expression…", "新增運算式…"),
    ("Edit expression…", "編輯運算式…"),
    ("Remove expression", "移除運算式"),
    ("Right-click: add, edit or remove an expression", "按右鍵：新增、編輯或移除運算式"),
    ("Expression", "運算式"),
    ("= {} at frame {}", "= {}（第 {} 影格）"),
    ("One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone.", "單一運算式，使用 Expression 節點的運算子與函式。可讀取 frame（影格）、fps、time（frame / fps）、curve（此設定的關鍵影格）、pi、e，以及以 節點.設定 表示的其他設定：Transform1.translate.x、Grade1.white[0]、Merge1.params[0]；此節點的設定只需寫其名稱。"),
    ("This setting in other expressions:", "其他運算式中的此設定："),
    ("{} (expression)", "{}（運算式）"),
    ("cycle: these expressions read each other ({})", "循環：這些運算式互相讀取（{}）"),
    ("the result is not a number (division by zero?)", "結果不是數字（除以零？）"),
    ("no setting “{}”", "沒有設定「{}」"),
    ("no setting “{}” (this node only has params[0] to params[15])", "沒有設定「{}」（此節點只有 params[0] 到 params[15]）"),
    ("“{}” holds several values: name one, e.g. “{}.x” or “{}[0]”", "「{}」包含多個值：請指定其中一個，例如「{}.x」或「{}[0]」"),
    ("“{}” is not a number", "「{}」不是數字"),
    ("unknown name “{}”: no node “{}”, nor a setting of this node", "未知名稱「{}」：沒有節點「{}」，也不是此節點的設定"),
    ("unknown name “{}” ({})", "未知名稱「{}」（{}）"),
    ("empty expression", "空白運算式"),
    ("end of expression expected (a single expression, without “name =”)", "預期運算式結尾（單一運算式，不含「名稱 =」）"),
    ("it reads itself through other expressions (cycle), or a setting whose expression fails", "它透過其他運算式讀取自身（循環），或讀取了運算式失敗的設定"),
];
