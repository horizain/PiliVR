package dev.pilivr.zipplayer

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.roundToInt

/** Playback control artwork shared with the desktop render checks. Inputs are presentation data only. */
data class NowPlaying(val title:String, val elapsed:Long, val duration:Long, val paused:Boolean,
                      val ended:Boolean, val seeking:Boolean, val message:String, val depth:Int,
                      val strength:Int, val inspection:Int, val screen:Int, val hz:Int,
                      val sourceW:Int,val sourceH:Int, val expanded:Boolean,val focus:Int=0,
                      val screenWidth:Int=52,val screenDistance:Int=31,val spaceDepth:Int=100,
                      val interpolate:Boolean=true,val captions:Int=0)

object Cinema {
    const val PLAY=5
    const val MENU=2
    const val FLAT=3
    const val SEEK=100
    const val CALIBRATE=101
    const val SCREEN=110
    const val OPTIONS=118
    const val HIDE=119
    const val STRENGTH=120
    const val INSPECT=130
    const val MAP=140
    const val SPACE_DEPTH=150
    const val INTERPOLATE=160
    const val CAPTIONS=170
    const val REWIND=141
    const val FORWARD=142
    const val L=285
    const val R=1251
    val levels=listOf("2D","轻微","标准","增强")
    val inspection=listOf("关闭","并排","画中画")
    val interpLabels=listOf("关闭","开启")
    var depths=listOf(322,518,644)
        private set
    @JvmStatic fun configureDepths(stageA:Boolean) {
        depths=if(stageA) listOf(448,518) else listOf(322,518,644)
    }
    @JvmStatic fun supportsDepth(w:Int)=w in depths
    @JvmStatic fun nextDepth(w:Int)=depths[(depths.indexOf(w)+1)%depths.size]
    @JvmStatic fun depthHeight(w:Int)=when(w){322->182;448->252;518->294;644->364;else->error("Unknown depth tier $w")}
    fun draw(c:Surface2D,state:NowPlaying):IntArray = PlayPanel(c,state).render()
    /** Directional navigation moves focus only. A/X activates the focused action. */
    @JvmStatic fun navigate(open:Boolean,current:Int,key:Int,strength:Int):Int {
        val rows=if(open)listOf(listOf(OPTIONS,HIDE),List(4){STRENGTH+it},depths,
            List(3){INSPECT+it},listOf(INTERPOLATE,INTERPOLATE+1),List(3){CAPTIONS+it},listOf(SCREEN,CALIBRATE))
            else listOf(listOf(MENU,REWIND,PLAY,FORWARD,FLAT,MAP,OPTIONS))
        val i=rows.indexOfFirst {current in it}
        if(i<0)return if(open) STRENGTH+strength.coerceIn(0,3) else PLAY
        if(key !in 6..9)return current
        val j=rows[i].indexOf(current)
        if(key==6||key==7)return rows[i][(j+if(key==6)-1 else 1).coerceIn(0,rows[i].lastIndex)]
        val other=rows[(i+if(key==8)-1 else 1).coerceIn(0,rows.lastIndex)]
        return other[((j+.5f)*other.size/rows[i].size).toInt().coerceIn(0,other.lastIndex)]
    }
}

internal fun Surface2D.veil(b:Box,active:Boolean=false,track:Int=0) {
    val rad=b.h/2
    if(!active)return
    if(lens(b,track))return
    // visionOS-style selection. The fill stays neutral so album art can show
    // through the control without inheriting the old blue/teal tint.
    gradient(b,rad,0x3cffffff,0x16ffffff)
    glow(b,rad,b.x+b.w/5,b.y-10,b.w.coerceAtLeast(100)/2,0x28ffffff)
    glow(b,rad,b.r-12,b.b+4,b.w/3,0x12ffffff)
    edge(b,rad,0x70f5f7fa,1.35f)
    edge(b.inset(3),rad-3,0x16ffffff,1f)
}

internal fun Surface2D.smoke(b:Box,rad:Int,strong:Boolean=false) {
    // Frosted neutral glass. Keep the lower edge darker for legibility over
    // bright SBS frames while preserving the image underneath the panel.
    for(i in 4 downTo 1) fill(b.inset(-i*4).copy(y=b.y-i*4+6),rad+i*4,0x03050a10)
    gradient(b,rad,if(strong)0x711b1e25 else 0x4d222832,
        if(strong)0x9a090b10.toInt() else 0x7210131b)
    glow(b,rad,b.x+b.w/5,b.y-33,b.w/2,0x24ffffff)
    glow(b,rad,b.r-68,b.y-21,b.w/3,0x10ffffff)
    edge(b,rad,0x68edf1f5,1.55f)
    edge(b.inset(3),rad-3,0x16ffffff,1.8f)
    gradient(Box(b.x+rad,b.y,b.w-2*rad,2),1,0x78ffffff,0x0affffff,true)
}

private class PlayPanel(val c:Surface2D,val s:NowPlaying) {
    private val regions=mutableListOf<Int>()
    private val white=0xfff7f8fb.toInt()
    private val label=0xc6d0d6dd.toInt()
    private fun hit(id:Int,b:Box){
        regions.addAll(listOf(id,b.x,b.y,b.r,b.b))
        if(s.focus==id)c.fill(Box(b.cx-14,b.b-4,28,3),2,0xbfffffff.toInt())
    }
    private fun mid(text:String,x:Int,y:Int,size:Int,col:Int=white,bold:Boolean=false) {
        c.text(text,x-c.measure(text,size,bold)*.5f,y+size*.344f,size,col,bold)
    }
    private fun pict(id:Int,icon:Icon,cx:Int,cy:Int,size:Int,color:Int=white,area:Int=90){
        val b=Box(cx-area/2,cy-area/2,area,area)
        c.veil(b.inset(4),id==Cinema.MAP && s.inspection!=0)
        hit(id,b)
        c.icon(icon,cx,cy,size,color)
    }
    private fun fit(raw:String,limit:Int,size:Int,bold:Boolean):String {
        if(c.measure(raw,size,bold)<=limit)return raw
        var word=raw
        while(word.isNotEmpty() && c.measure(word+"…",size,bold)>limit)
            word=word.substring(0,word.offsetByCodePoints(word.length,-1))
        return word+"…"
    }
    private fun skip(cx:Int,cy:Int,forward:Boolean){
        c.veil(Box(cx-43,cy-43,86,86))
        val sign=if(forward)1f else -1f
        c.path(FloatArray(72){ i ->
            val a=-PI/2+((i/2)/35.0)*(PI*1.8)
            if(i%2==0)cx+sign*(25*cos(a)).toFloat() else cy+(25*sin(a)).toFloat()
        },white,3.8f)
        c.path(floatArrayOf(cx-9*sign,cy-35f,cx+1*sign,cy-25f,cx-9*sign,cy-15f),white,3.8f)
        mid("10",cx,cy+2,22,white,true)
        hit(if(forward)Cinema.FORWARD else Cinema.REWIND,Box(cx-47,cy-46,94,94))
    }
    private fun transport(){
        val b=Box(95,194,1346,250)
        c.smoke(b,85)
        val y=285
        pict(Cinema.MENU,Icon.BACK,165,y,39,white,76)
        val name=fit(s.title.ifBlank{"PiliVR"},335,36,true)
        c.text(name,221f,298f,36,white,true)
        skip(635,y,false)
        skip(901,y,true)
        val play=Box(709,y-59,118,118)
        c.veil(play.inset(3),s.paused||s.ended)
        if(s.paused || s.ended)c.icon(if(s.ended)Icon.RELOAD else Icon.PLAY,769,y,59,white)
        else for (dx in listOf(-11,11)) c.fill(Box(768+dx-6,y-25,12,50),5,white)
        hit(Cinema.PLAY,play)
        val mode=Box(1020,y-40,120,80)
        c.veil(mode,s.strength>0)
        mid(if(s.strength>0)"3D" else "2D",mode.cx,y,35,white,true)
        hit(Cinema.FLAT,mode)
        pict(Cinema.MAP,Icon.DEPTH,1216,y,47,if(s.inspection!=0)white else label)
        pict(Cinema.OPTIONS,Icon.SLIDERS,1335,y,47)
        val t=s.elapsed.coerceAtLeast(0)
        val x=Cinema.L+((Cinema.R-Cinema.L)*(if(s.duration>0)t.toDouble()/s.duration else 0.0).coerceIn(0.0,1.0)).roundToInt()
        val sy=386
        mid(duration(t/1000),211,sy,25)
        mid(if(s.duration>0)duration(s.duration/1000) else "–:––",1325,sy,25,label)
        c.fill(Box(Cinema.L,sy-4,Cinema.R-Cinema.L,8),4,0x4affffff)
        if(x>Cinema.L)c.fill(Box(Cinema.L,sy-4,x-Cinema.L,8),4,white)
        val r=if(s.seeking)16 else 11
        c.fill(Box(x-r-6,sy-r-6,2*r+12,2*r+12),r+6,0x24ffffff)
        c.fill(Box(x-r,sy-r,2*r,2*r),r,white)
        if(s.duration>0)hit(Cinema.SEEK,Box(Cinema.L-24,sy-34,Cinema.R-Cinema.L+48,68))
        c.fill(Box(678,484,180,10),5,0x9affffff.toInt())
        if(s.message.isNotEmpty()){
            val text=fit(s.message,1000,28,false)
            val w=(c.measure(text,28,false)+88).toInt()
            val m=Box(768-w/2,79,w,78)
            c.smoke(m,39,true)
            mid(text,768,m.cy,28,white)
        }
    }
    private fun row(y:Int,title:String,icon:Icon,labels:List<String>,index:Int,actions:List<Int>){
        c.icon(icon,315,y,32,label)
        c.text(title,353f,y+10f,29,white,true)
        val rail=Box(554,y-34,701,68)
        val w=(rail.w-12)/labels.size
        labels.forEachIndexed{i,v->
            val cell=Box(rail.x+6+i*w,rail.y+5,w,58)
            val selected=i==index
            if(selected)c.veil(cell.copy(x=cell.x+6,w=cell.w-12),true,y)
            mid(v,cell.cx,y,27,if(selected)white else 0xddffffff.toInt(),selected)
            hit(actions[i],cell)
        }
    }
    private fun settings(){
        val card=Box(221,25,1094,590)
        c.smoke(card,52,true)
        pict(Cinema.OPTIONS,Icon.BACK,306,104,38,white,74)
        c.text("播放设置",361f,118f,41,white,true)
        c.text("单眼 ${s.screen}    ·    ${s.hz} Hz",857f,113f,25,label,false)
        pict(Cinema.HIDE,Icon.CLOSE,1230,104,36,label,74)
        for(yy in listOf(148,220,292,364,436,508))c.fill(Box(284,yy,968,1),0,0x22e7edf2)
        row(184,"立体强度",Icon.EYE,Cinema.levels,s.strength,List(4){Cinema.STRENGTH+it})
        row(256,"估深分辨率",Icon.LAYERS,Cinema.depths.map{"$it×${Cinema.depthHeight(it)}"},Cinema.depths.indexOf(s.depth),Cinema.depths)
        row(328,"深度图",Icon.DEPTH,Cinema.inspection,s.inspection,List(3){Cinema.INSPECT+it})
        row(400,"运动插帧",Icon.LAYERS,Cinema.interpLabels,if(s.interpolate)1 else 0,listOf(Cinema.INTERPOLATE,Cinema.INTERPOLATE+1))
        row(472,"字幕处理",Icon.LAYERS,
            listOf("关闭",if(s.interpolate)"需关插帧" else "硬字幕保护","内封首轨"),
            s.captions,List(3){Cinema.CAPTIONS+it})
        for(i in 0..1){
            val b=Box(278+i*504,519,475,76)
            c.veil(b.inset(3))
            val icon=if(i==0)Icon.SCREEN else Icon.AIM
            c.icon(icon,b.x+37,b.cy,34,label)
            c.text(if(i==0)"银幕与距离" else "瞳距与标定",b.x+76f,b.cy+10f,28,white,true)
            c.icon(Icon.NEXT,b.r-34,b.cy,26,SUB)
            hit(if(i==0)Cinema.SCREEN else Cinema.CALIBRATE,b)
        }
    }
    fun render():IntArray{
        if(s.expanded)settings() else transport()
        return regions.toIntArray()
    }
}
