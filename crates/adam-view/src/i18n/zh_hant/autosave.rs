//! Traditional Chinese translations (English source text, Traditional Chinese text): the keys of fr_autosave.rs.

pub const PAIRS: &[(&str, &str)] = &[
    ("Gear Comp did not close properly", "Gear Comp 未正常關閉"),
    ("A newer backup of this scene was found", "找到此場景較新的備份"),
    ("Restore the unsaved scene from {}?", "要還原 {} 的未儲存場景嗎？"),
    ("A backup of {} from {} is newer than the saved file ({}). Restore it?", "{} 於 {} 的備份比已儲存的檔案（{}）更新。要還原嗎？"),
    ("Restore", "還原"),
    ("Delete backup", "刪除備份"),
    ("Restore backup", "還原備份"),
    ("{} is also open elsewhere ({}). Its backup there is left untouched.", "{} 也在其他地方開啟（{}）。該處的備份不會更動。"),
    ("Open saved file", "開啟已儲存的檔案"),
    ("Scene restored from the backup of {}. Save to keep the changes.", "已從 {} 的備份還原場景。請儲存以保留變更。"),
    ("The backup {} cannot be read: {}", "無法讀取備份 {}：{}"),
    ("{} was kept, renamed {}.", "已保留 {}，並重新命名為 {}。"),
    ("\n\nBackup (less than a minute old), offered at the next start:\n{}", "\n\n備份（不到一分鐘前），下次啟動時提供：\n{}"),
];
