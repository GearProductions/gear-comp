//! Simplified Chinese translations (English source text, Simplified Chinese text): the keys of fr_autosave.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp did not close properly", "Gear Comp 未正常关闭"),
    ("A newer backup of this scene was found", "找到此场景的较新备份"),
    ("Restore the unsaved scene from {}?", "是否从 {} 恢复未保存的场景？"),
    ("A backup of {} from {} is newer than the saved file ({}). Restore it?", "{} 的备份（{}）比已保存的文件（{}）更新。是否恢复？"),
    ("Restore", "恢复"),
    ("Delete backup", "删除备份"),
    ("Restore backup", "恢复备份"),
    ("{} is also open elsewhere ({}). Its backup there is left untouched.", "{} 也在其他位置打开（{}）。那里的备份保持不变。"),
    ("Open saved file", "打开已保存的文件"),
    ("Scene restored from the backup of {}. Save to keep the changes.", "已从 {} 的备份恢复场景。请保存以保留更改。"),
    ("The backup {} cannot be read: {}", "无法读取备份 {}：{}"),
    ("{} was kept, renamed {}.", "{} 已保留，重命名为 {}。"),
    ("\n\nBackup (less than a minute old), offered at the next start:\n{}", "\n\n备份（不到一分钟前），将在下次启动时提供：\n{}"),
];
