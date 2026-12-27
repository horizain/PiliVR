package dev.pilivr.zipplayer

internal const val NIGHT_COVER_TINT = 0x28081726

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
    ink = 0xff1d2c3e.toInt(), strong = 0xff101f30.toInt(),
    sub = 0xff405469.toInt(), muted = 0xff516579.toInt(),
    accent = 0xff076763.toInt(), selected = 0xffd3efec.toInt(), selectedStroke = 0xff54a8a4.toInt(),
    action = 0xff086e6b.toInt(), onAction = -1,
    panel = 0xf5ffffff.toInt(), control = 0xffedf3f8.toInt(),
    stroke = 0xffcfdde7.toInt(), track = 0xffc1d1dc.toInt(),
    featureStart = 0xffe7f1fa.toInt(), featureEnd = 0xffccebe7.toInt(),
    success = 0xff136f45.toInt(), warning = 0xff984b0e.toInt()
)

internal val nightPalette = UiPalette(
    ink = 0xffdce8f3.toInt(), strong = 0xffe6f1fc.toInt(),
    sub = 0xffafc2d5.toInt(), muted = 0xff99afc4.toInt(),
    accent = 0xff81dcd6.toInt(), selected = 0xff1c414a.toInt(), selectedStroke = 0xff499895.toInt(),
    action = 0xff74cec8.toInt(), onAction = 0xff092329.toInt(),
    panel = 0xff182639.toInt(), control = 0xff263549.toInt(),
    stroke = 0xff30455b.toInt(), track = 0xff40586e.toInt(),
    featureStart = 0xff1d314b.toInt(), featureEnd = 0xff14393f.toInt(),
    success = 0xff80dfb0.toInt(), warning = 0xffffbc83.toInt()
)
