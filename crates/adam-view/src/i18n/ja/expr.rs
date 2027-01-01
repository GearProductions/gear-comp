//! Japanese translations (English source text, Japanese text): the keys of fr_expr.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Add expression…", "エクスプレッションを追加…"),
    ("Edit expression…", "エクスプレッションを編集…"),
    ("Remove expression", "エクスプレッションを削除"),
    ("Right-click: add, edit or remove an expression", "右クリック：エクスプレッションの追加、編集、削除"),
    ("Expression", "エクスプレッション"),
    ("= {} at frame {}", "= {}（フレーム {}）"),
    ("One expression, with the operators and functions of the Expression node. It reads frame, fps, time (frame / fps), curve (this setting's keys), pi, e, and other settings as Node.setting: Transform1.translate.x, Grade1.white[0], Merge1.params[0]; a setting of this node by its name alone.", "Expression ノードの演算子と関数を使った 1 つのエクスプレッションです。frame、fps、time（frame / fps）、curve（この設定のキー）、pi、e、および他の設定を Node.setting の形式で参照できます（Transform1.translate.x、Grade1.white[0]、Merge1.params[0]）。このノードの設定は名前だけで参照できます。"),
    ("This setting in other expressions:", "この設定を参照している他のエクスプレッション："),
    ("{} (expression)", "{}（エクスプレッション）"),
    ("cycle: these expressions read each other ({})", "循環：これらのエクスプレッションが互いを参照しています（{}）"),
    ("the result is not a number (division by zero?)", "結果が数値ではありません（ゼロ除算？）"),
    ("no setting “{}”", "設定「{}」がありません"),
    ("no setting “{}” (this node only has params[0] to params[15])", "設定「{}」がありません（このノードには params[0]～params[15] しかありません）"),
    ("“{}” holds several values: name one, e.g. “{}.x” or “{}[0]”", "「{}」は複数の値を持っています。「{}.x」や「{}[0]」のように 1 つを指定してください"),
    ("“{}” is not a number", "「{}」は数値ではありません"),
    ("unknown name “{}”: no node “{}”, nor a setting of this node", "不明な名前「{}」：ノード「{}」も、このノードの設定もありません"),
    ("unknown name “{}” ({})", "不明な名前「{}」（{}）"),
    ("empty expression", "空のエクスプレッション"),
    ("end of expression expected (a single expression, without “name =”)", "エクスプレッションの終わりが必要です（「name =」なしの単一のエクスプレッション）"),
    ("it reads itself through other expressions (cycle), or a setting whose expression fails", "他のエクスプレッションを介して自身を参照している（循環）か、エクスプレッションが失敗している設定を参照しています"),
];
