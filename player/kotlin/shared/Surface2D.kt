package dev.pilivr.zipplayer

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Both Android Canvas and the desktop preview paint these same logical coordinates. */
interface Surface2D {
    // A GPU surface may render selected lenses independently of the text.
    fun lens(b:Box,track:Int):Boolean = false
    fun clearLenses() {}
    fun beginList(top:Int,bottom:Int,offset:Int)
    fun endList()
    fun fill(b: Box, radius: Int, color: Int)
    fun edge(b: Box, radius: Int, color: Int, stroke: Float)
    fun gradient(b: Box, radius: Int, a: Int, z: Int, horizontal: Boolean=false)
    fun glow(b: Box, radius: Int, x: Int, y: Int, spread: Int, color: Int)
    fun path(points: FloatArray, color: Int, stroke: Float = 0f)
    fun text(s: String, x: Float, baseline: Float, size: Int, color: Int, bold: Boolean)
    fun measure(s: String, size: Int, bold: Boolean): Float
    fun photo(ref: String, b: Box, radius: Int): Boolean
    fun preload(ref: String) {}
    fun code(link: String, b: Box)
    fun beginClip(b: Box, offsetY: Int = 0) { beginList(b.y, b.b, offsetY) }
    fun endClip() { endList() }
    fun browseBackdrop(frame: Box, edgeMode: EdgeMode, fadeStrength: Float, nightMode: Boolean) {
        val glass = edgeMode == EdgeMode.GLASS
        val fade = ((fadeStrength - 0.08f) / 0.37f).coerceIn(0f, 1f)
        if (glass) {
            glow(frame.inset(-8), 60, frame.cx, frame.b - 20, frame.w / 2, 0x2017171a)
        }
        if (nightMode) {
            // Limit light leaking through the panel in passthrough even at maximum fade.
            val alpha = (if (glass) 250 else 248 - (fade * 12).toInt()) shl 24
            gradient(frame, 50, alpha or 0x191c22, alpha or 0x101115)
            glow(frame, 50, frame.x + 240, frame.y - 40, 860, 0x126c7887)
        } else {
            val alpha = (if (glass) 247 else 240 - (fade * 24).toInt()) shl 24
            gradient(frame, 50, alpha or 0xf7f6f2, alpha or 0xecece8)
            glow(frame, 50, frame.x + 240, frame.y - 40, 860, 0x55ffffff)
        }
        if (glass) {
            gradient(Box(frame.x + 48, frame.y + 1, frame.w - 96, 3), 2, 0x00ffffff,
                if (nightMode) 0x45ffffff else 0xf2ffffff.toInt(), true)
        }
    }
    fun backdropDarkPane(frame: Box, edgeMode: EdgeMode = EdgeMode.FADE) {
        if (edgeMode == EdgeMode.GLASS) {
            gradient(frame, 28, 0xd918202b.toInt(), 0xdc101722.toInt())
            edge(frame, 28, 0x36ffffff, 1.2f)
            gradient(Box(frame.x + 28, frame.y + 1, frame.w - 56, 2), 1, 0x48ffffff, 0x00ffffff, true)
        } else {
            gradient(frame, 28, 0xa8101722.toInt(), 0xa80b111b.toInt())
            edge(frame, 28, 0x16ffffff, 1f)
        }
    }
    fun backdrop(frame: Box) {
        gradient(frame,56,0xb41c1c1c.toInt(),0xcc101010.toInt())
        glow(frame,56,144,115,729,0x18ffffff)
        glow(frame,56,1250,823,624,0x0fffffff)
        glow(frame,56,593,820,592,0x0cffffff)
        glow(frame,56,1290,-246,776,0x09ffffff)
    }
}

internal const val MINT = -1 // Neutral foreground on the glass controls.
internal val INK = 0xfff5f9ff.toInt()
internal val SUB = 0xffbed0df.toInt()
internal val SOFT = 0xff96afc2.toInt()
internal val NIGHT = 0xff071e26.toInt()
internal const val GLASS = 0x18ffffff
internal const val LINE = 0x38e4f8ff
internal val PALE = 0xffdffaf3.toInt()
internal val WARM = 0xffffc894.toInt()

internal enum class Icon {
    PLAY, BACK, NEXT, UP, SEARCH, ACCOUNT, HEART, CLOCK, SAVED, HOME, SLIDERS, LOCAL, HISTORY, ADD,
    EYE, SCREEN, STAR, CHECK, CLOSE, MORE, DELETE, RELOAD, KEYBOARD, EXIT, COMMENT, LIST, AIM, DEPTH, LAYERS, DOWN,
    SPLIT, EXPAND, MINUS, PLUS, SUN, MOON
}

internal fun Surface2D.icon(kind: Icon, x: Int, y: Int, size: Int, color: Int) {
    val factor=size/32f
    val weight=(2.35f*factor).coerceAtLeast(1.8f)
    fun shape(solid: Boolean, pts: IntArray) {
        path(FloatArray(pts.size) { (if (it%2==0) x else y) + (pts[it]-16)*factor },
            color,if (solid) 0f else weight)
    }
    fun line(vararg pts:Int)=shape(false,pts)
    fun solid(vararg pts:Int)=shape(true,pts)
    fun circle(cx:Int,cy:Int,r:Int,solid:Boolean=false) {
        val width=(2*r*factor+.5f).toInt()
        val b=Box((x+(cx-16-r)*factor+.5f).toInt(),(y+(cy-16-r)*factor+.5f).toInt(),width,width)
        if (solid) fill(b,width,color) else edge(b,width,color,weight)
    }
    when(kind) {
        Icon.SUN -> {
            circle(16,16,7)
            line(16,2,16,5);line(16,27,16,30);line(2,16,5,16);line(27,16,30,16)
            line(6,6,8,8);line(24,24,26,26);line(6,26,8,24);line(24,8,26,6)
        }
        Icon.MOON -> line(15,3,10,5,6,8,4,12,3,16,4,21,7,25,11,28,16,29,
            21,28,25,25,28,21,29,17,25,19,21,19,17,17,14,14,13,10,13,7,15,3)
        Icon.DEPTH -> {
            edge(Box((x-13*factor).toInt(),(y-10*factor).toInt(),(26*factor).toInt(),(20*factor).toInt()),(4*factor).toInt(),color,weight)
            line(16,6,16,26)
            solid(18,10,21,10,24,13,24,19,21,22,18,22)
            line(13,11,10,11,8,14,8,18,10,21,13,21)
        }
        Icon.LAYERS -> {line(2,11,16,4,30,11,16,18,2,11);line(3,17,16,24,29,17);line(3,23,16,30,29,23)}
        Icon.PLAY -> solid(7,3,9,3,29,15,29,17,9,29,7,29)
        Icon.BACK -> line(20,5,9,16,20,27)
        Icon.NEXT -> line(12,5,23,16,12,27)
        Icon.UP -> line(5,20,16,10,27,20)
        Icon.DOWN -> line(5,10,16,20,27,10)
        Icon.SEARCH -> { circle(14,14,10);line(22,22,29,29) }
        Icon.ACCOUNT -> { circle(16,10,5);line(5,27,7,22,11,20,16,19,21,20,25,22,27,27) }
        Icon.HEART -> line(16,27,5,16,3,10,6,5,11,4,16,8,21,4,26,5,29,10,27,16,16,27)
        Icon.SAVED -> line(7,28,7,5,8,4,24,4,25,5,25,28,16,22,7,28)
        Icon.HOME -> line(2,15,16,3,30,15,27,15,27,28,19,28,19,20,13,20,13,28,5,28,5,15,2,15)
        Icon.CLOCK -> { circle(16,16,12);line(16,8,16,16,22,19) }
        Icon.HISTORY -> {
            line(3,6,3,13,10,13)
            path(FloatArray(46) { i ->
                val a=(3.45+5.25*(i/2)/22)
                if(i%2==0) x+((12*cos(a)+.5)*factor).toFloat()
                else y+((12*sin(a))*factor).toFloat()
            },color,weight)
            line(16,10,16,16,21,19)
        }
        Icon.LOCAL -> line(3,8,5,6,13,6,16,10,27,10,29,12,29,25,27,27,5,27,3,25,3,8)
        Icon.SLIDERS -> {
            line(3,9,8,9);circle(12,9,4);line(16,9,29,9)
            line(3,23,16,23);circle(20,23,4);line(24,23,29,23)
        }
        Icon.ADD -> {line(5,16,27,16);line(16,5,16,27)}
        Icon.EYE -> {line(2,16,6,10,11,7,16,6,21,7,26,10,30,16,26,22,21,25,16,26,11,25,6,22,2,16);circle(16,16,5)}
        Icon.SCREEN -> { line(3,7,29,7,29,24,3,24,3,7);line(11,29,21,29) }
        Icon.STAR -> line(16,3,20,11,29,12,22,19,24,28,16,24,8,28,10,19,3,12,12,11,16,3)
        Icon.CHECK -> line(4,16,12,24,28,7)
        Icon.CLOSE -> {line(7,7,25,25);line(25,7,7,25)}
        Icon.MORE -> {for (i in 7..25 step 9) circle(i,16,2,true)}
        Icon.DELETE -> {line(29,6,12,6,2,16,12,26,29,26,29,6);line(14,12,22,20);line(22,12,14,20)}
        Icon.RELOAD -> {
            path(FloatArray(50) { i ->
                val a=.12+1.8*PI*(i/2)/24
                if(i%2==0) x+(11*cos(a)*factor).toFloat() else y+(11*sin(a)*factor).toFloat()
            },color,weight)
            line(26,3,26,11,18,11)
        }
        Icon.KEYBOARD -> {
            line(2,6,30,6,30,26,2,26,2,6)
            for(i in 7..25 step 6) {circle(i,12,1,true);circle(i,16,1,true)}
            line(10,21,22,21)
        }
        Icon.EXIT -> {line(15,4,5,4,5,28,15,28);line(12,16,29,16,23,10);line(29,16,23,22)}
        Icon.COMMENT -> {line(4,5,28,5,28,22,15,22,9,28,9,22,4,22,4,5);line(10,13,22,13)}
        Icon.LIST -> for (i in 7..25 step 9) {circle(5,i,2,true);line(11,i,28,i)}
        Icon.AIM -> {circle(16,16,10);circle(16,16,2,true);line(16,2,16,7);line(16,25,16,30);line(2,16,7,16);line(25,16,30,16)}
        Icon.SPLIT -> {line(3,5,29,5,29,27,3,27,3,5);line(13,5,13,27)}
        Icon.EXPAND -> {line(4,12,4,4,12,4);line(20,4,28,4,28,12);line(4,20,4,28,12,28);line(28,20,28,28,20,28)}
        Icon.MINUS -> line(6,16,26,16)
        Icon.PLUS -> {line(5,16,27,16);line(16,5,16,27)}
    }
}
