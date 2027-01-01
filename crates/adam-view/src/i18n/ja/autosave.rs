//! Japanese translations (English source text, Japanese text): the keys of fr_autosave.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp did not close properly", "Gear Comp は正常に終了しませんでした"),
    ("A newer backup of this scene was found", "このシーンのより新しいバックアップが見つかりました"),
    ("Restore the unsaved scene from {}?", "{} の未保存のシーンを復元しますか？"),
    ("A backup of {} from {} is newer than the saved file ({}). Restore it?", "{} のバックアップ（{}）は保存済みファイル（{}）より新しいです。復元しますか？"),
    ("Restore", "復元"),
    ("Delete backup", "バックアップを削除"),
    ("Restore backup", "バックアップを復元"),
    ("{} is also open elsewhere ({}). Its backup there is left untouched.", "{} は別の場所でも開かれています（{}）。そちらのバックアップには手を加えません。"),
    ("Open saved file", "保存済みファイルを開く"),
    ("Scene restored from the backup of {}. Save to keep the changes.", "{} のバックアップからシーンを復元しました。変更を残すには保存してください。"),
    ("The backup {} cannot be read: {}", "バックアップ {} を読み込めません：{}"),
    ("{} was kept, renamed {}.", "{} は {} に名前を変更して保持しました。"),
    ("\n\nBackup (less than a minute old), offered at the next start:\n{}", "\n\nバックアップ（1 分以内のもの）、次回起動時に復元を提案します：\n{}"),
];
