package dev.pilivr.zipplayer

internal const val NIGHT_COVER_TINT = 0x2409090b

/** UI colors only. Video, calibration marks and login codes retain their own colors. */
internal class UiPalette(
    val ink: Int, val strong: Int, val sub: Int, val muted: Int,
    val accent: Int, val selected: Int, val selectedStroke: Int,
    val action: Int, val onAction: Int,
    val panel: Int, val control: Int, val stroke: Int, val track: Int,
    val featureStart: Int, val featureEnd: Int,
    val success: Int, val warning: Int
)

internal val lightPalette = UiPalette(
    ink = 0xff202126.toInt(), strong = 0xff15161a.toInt(),
    sub = 0xff484a50.toInt(), muted = 0xff595c62.toInt(),
    accent = 0xff195576.toInt(), selected = 0xffe1eff5.toInt(), selectedStroke = 0xff78a5bb.toInt(),
    action = 0xff242326.toInt(), onAction = -1,
    panel = 0xf5ffffff.toInt(), control = 0xffececed.toInt(),
    stroke = 0x1f252528.toInt(), track = 0xffc7c8cb.toInt(),
    featureStart = 0xffffffff.toInt(), featureEnd = 0xffe6edf0.toInt(),
    success = 0xff136f45.toInt(), warning = 0xff984b0e.toInt()
)

internal val nightPalette = UiPalette(
    ink = 0xffdfe1e5.toInt(), strong = 0xffecedf0.toInt(),
    sub = 0xffbdc1c9.toInt(), muted = 0xffa3a8b2.toInt(),
    accent = 0xffa8dce8.toInt(), selected = 0xff314751.toInt(), selectedStroke = 0xff6895a3.toInt(),
    action = 0xffcddae1.toInt(), onAction = 0xff191d23.toInt(),
    panel = 0xff22252b.toInt(), control = 0xff30343b.toInt(),
    stroke = 0x19ffffff.toInt(), track = 0xff515862.toInt(),
    featureStart = 0xff2b3038.toInt(), featureEnd = 0xff20292e.toInt(),
    success = 0xff80dfb0.toInt(), warning = 0xffffbc83.toInt()
)
