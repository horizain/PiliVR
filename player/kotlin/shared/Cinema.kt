package dev.pilivr.zipplayer

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.roundToInt

/** Playback control artwork shared with the desktop render checks. Inputs are presentation data only. */
data class NowPlaying @JvmOverloads constructor(val title:String, val elapsed:Long, val duration:Long, val paused:Boolean,
                      val ended:Boolean, val seeking:Boolean, val message:String, val depth:Int,
                      val strength:Int, val inspection:Int, val screen:Int, val hz:Int,
                      val sourceW:Int,val sourceH:Int, val expanded:Boolean,val focus:Int=0,
                      val screenWidth:Int=52,val screenDistance:Int=31,val spaceDepth:Int=100,
                      val interpolate:Boolean=true,val captions:Int=0,val edgeMode:Int=1,
                      val fadeStrength:Float=0.16f,val playlistOpen:Boolean=false,val stereoFormat:Int=0,
                      val audioOffsetMs:Int=0, val playbackRate:Float=1.0f, val danmakuEnabled:Boolean=true,
                      val danmakuArea:Float=0.50f, val isLive:Boolean=false, val passthroughMode:Boolean=false,
                      val ldiMode:Int=0, val contentPreset:Int=0, val hudMask:Boolean=false,
                      val localDecoder:Boolean=false, val softwareDecoder:Boolean=false, val ecoMotion:Boolean=false,
                      val playbackHz:Int=0, val nightMode:Boolean=false) {
    val motionIndex:Int get()=if(!interpolate)0 else if(ecoMotion)2 else 1
    // Match the user's playback request, not the rate of a paused menu.
    val displayIndex:Int get()=Cinema.displayPresets.indexOfFirst { it.matches(screen,playbackHz) }
}

data class DisplayPreset(val action:Int,val eye:Int,val hz:Int) {
    val label="$eye · $hz Hz"
    fun matches(width:Int,requestedHz:Int)=width==eye && requestedHz==hz
}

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
    const val LDI_MODE=165
    const val CONTENT_PRESET = 167
    const val HUD_MASK = 168
    const val CAPTIONS=170
    const val REWIND=141
    const val FORWARD=142
    const val DOCK_HOME=201
    const val DOCK_TOGGLE_LIST=202
    const val DOCK_EDGE_GLASS=203
    const val DOCK_EDGE_FADE=204
    const val DOCK_LOCAL=205
    const val DOCK_FOCUS=206
    const val DOCK_DANMAKU=207
    const val DOCK_PASSTHROUGH=208
    const val DOCK_DECODER=209
    const val STEREO_FORMAT_BASE=210
    const val AUDIO_OFFSET_LESS=216
    const val AUDIO_OFFSET_MORE=217
    const val PLAYBACK_RATE_BASE=220
    const val DANMAKU_AREA_BASE=230
    const val NIGHT_MODE=240
    const val EDGE_FADE_TRACK=198
    const val L=285
    const val R=1251
    const val DOCK_SEEK_L=1030
    const val DOCK_SEEK_R=1418
    @JvmField val playbackRates = floatArrayOf(0.5f, 1.0f, 1.25f, 1.5f, 2.0f)
    @JvmField val danmakuAreas = floatArrayOf(0.0f, 0.25f, 0.50f, 1.0f)
    @JvmStatic fun seekRatio(x:Int,dock:Boolean=false):Float {
        val l=if(dock) DOCK_SEEK_L else L
        val r=if(dock) DOCK_SEEK_R else R
        return ((x-l).toFloat()/(r-l)).coerceIn(0f,1f)
    }
    val levels=listOf("2D","轻微","标准","增强")
    val inspection=listOf("关闭","并排","画中画")
    val interpLabels=listOf("关闭","2 倍","省电 40 帧")
    val interpActions=List(interpLabels.size){INTERPOLATE+it}
    val displayPresets=listOf(DisplayPreset(175,1920,72),DisplayPreset(176,2400,90))
    val displayActions=displayPresets.map { it.action }
    val displayLabels=displayPresets.map { it.label }
    @JvmStatic fun displayPreset(action:Int)=displayPresets.firstOrNull { it.action==action }
    @JvmStatic fun displayPresetForEye(eye:Int)=displayPresets.firstOrNull { it.eye==eye }
    var depths=listOf(322,518,644)
        private set
    @JvmStatic fun configureDepths(stageA:Boolean) {
        depths=if(stageA) listOf(448,518) else listOf(320,384,512)
    }
    @JvmStatic fun supportsDepth(w:Int)=w in depths
    @JvmStatic fun nextDepth(w:Int)=depths[(depths.indexOf(w)+1)%depths.size]
    @JvmStatic fun depthHeight(w:Int)=when(w){320->192;384->224;512->288;448->252;518->294;322->182;644->364;else->error("Unknown depth tier $w")}
    fun draw(c:Surface2D,state:NowPlaying):IntArray = PlayPanel(c,state).render()
    fun drawDock(c:Surface2D,state:NowPlaying):IntArray {
        val out=mutableListOf<Int>()
        val night=if(state.nightMode) nightPalette else null
        val white=night?.ink ?: 0xffeef1f4.toInt()
        val accent=night?.accent ?: white
        fun toggle(b:Box,active:Boolean):Int {
            c.veil(b,active,state.nightMode,useLens=false)
            return if(active) accent else white
        }
        fun hit(id:Int,b:Box){out.addAll(listOf(id,b.x,b.y,b.r,b.b))}
        fun mid(text:String,cx:Int,cy:Int,size:Int,color:Int=white,bold:Boolean=false) {
            c.text(text,cx-c.measure(text,size,bold)*.5f,cy+size*.35f,size,color,bold)
        }
        fun label(text:String,x:Int,cy:Int,size:Int,color:Int=white,bold:Boolean=false) {
            c.text(text,x.toFloat(),cy+size*.35f,size,color,bold)
        }
        // Authored in the 1536x640 independent Dock quad coordinate space (PH=640).
        if(state.message.isNotEmpty()){
            val msg=state.message.take(64)
            val mw=(c.measure(msg,26,false)+76).toInt().coerceAtMost(1344)
            val mb=Box(768-mw/2,152,mw,68)
            c.smoke(mb,34,state.nightMode,strong=true)
            mid(msg,768,mb.cy,26,white)
        }
        val pill=Box(96,262,1344,108)
        c.glow(pill.inset(-4),58,pill.cx,pill.b+4,680,0x28000000)
        if(state.nightMode)c.nightGlass(pill,54,true) else {
            c.gradient(pill,54,0xeb1a202b.toInt(),0xeb141a24.toInt())
            c.edge(pill,54,0x3cffffff,1.4f)
            c.gradient(Box(pill.x+48,pill.y+1,pill.w-96,2),1,0x38ffffff,0x00ffffff,true)
        }

        val cy=pill.cy
        val home=Box(112,cy-28,52,56)
        c.fill(home,28,0x14ffffff)
        c.icon(Icon.BACK,home.cx,home.cy,28,white)
        hit(DOCK_HOME,home)

        val split=Box(170,cy-28,52,56)
        c.icon(Icon.SPLIT,split.cx,split.cy,30,toggle(split,state.playlistOpen))
        hit(DOCK_TOGGLE_LIST,split)

        c.fill(Box(228,cy-28,172,56),28,if(state.nightMode)0x0fffffff else 0x22ffffff)
        val glassOn=state.edgeMode==EdgeMode.GLASS.code
        val glass=Box(232,cy-24,80,48)
        val fade=Box(316,cy-24,80,48)
        val selectedEdge=if(glassOn)glass else fade
        if(state.nightMode)c.nightSelection(selectedEdge,24) else {
            c.fill(selectedEdge,24,0xffffffff.toInt())
            if(glassOn)c.edge(glass,24,0x66ffffff,1f) else c.fill(glass,24,0x10ffffff)
        }
        val selectedInk=night?.accent ?: 0xff1d2430.toInt()
        mid("玻璃框",glass.cx,glass.cy,19,if(glassOn)selectedInk else white,glassOn)
        mid("渐隐",fade.cx,fade.cy,19,if(!glassOn)selectedInk else white,!glassOn)
        hit(DOCK_EDGE_GLASS,glass)
        hit(DOCK_EDGE_FADE,fade)

        val pt=Box(406,cy-28,82,56)
        mid(if(state.passthroughMode)"通透" else "沉浸",pt.cx,pt.cy,20,toggle(pt,state.passthroughMode),state.passthroughMode)
        hit(DOCK_PASSTHROUGH,pt)

        val local=Box(494,cy-28,98,56)
        c.fill(local,28,0x14ffffff)
        c.icon(Icon.LOCAL,local.x+24,local.cy,24,white)
        label("本地",local.x+42,local.cy,19)
        hit(DOCK_LOCAL,local)

        val flat=Box(600,cy-28,76,56)
        mid(if(state.strength>0)"3D" else "2D",flat.cx,flat.cy,22,toggle(flat,state.strength>0),true)
        hit(FLAT,flat)

        val dm=Box(684,cy-28,60,56)
        if(state.localDecoder){
            mid("软解",dm.cx,dm.cy,19,toggle(dm,state.softwareDecoder),true)
            hit(DOCK_DECODER,dm)
        }else{
            mid("弹",dm.cx,dm.cy,23,toggle(dm,state.danmakuEnabled),true)
            hit(DOCK_DANMAKU,dm)
        }

        val map=Box(752,cy-28,56,56)
        c.icon(Icon.DEPTH,map.cx,map.cy,27,toggle(map,state.inspection!=0))
        hit(MAP,map)

        val opt=Box(816,cy-28,56,56)
        c.fill(opt,28,0x14ffffff)
        c.icon(Icon.SLIDERS,opt.cx,opt.cy,27,toggle(opt,state.expanded))
        hit(OPTIONS,opt)

        val focus=Box(880,cy-28,56,56)
        c.fill(focus,28,0x14ffffff)
        c.icon(Icon.EXPAND,focus.cx,focus.cy,27,white)
        hit(DOCK_FOCUS,focus)

        c.fill(Box(946,cy-18,1,36),0,0x2affffff)
        val play=Box(956,cy-28,56,56)
        if(state.paused||state.ended)c.icon(Icon.PLAY,play.cx,play.cy,26,toggle(play,true))
        else for(dx in listOf(-6,6))c.fill(Box(play.cx+dx-3,cy-13,6,26),3,white)
        hit(PLAY,play)

        if(state.isLive){
            val livePill=Box(1024,cy-22,396,44)
            c.fill(livePill,22,0x2eff3b4b)
            c.edge(livePill,22,0x44ff6b78,1f)
            c.fill(Box(livePill.x+26,cy-7,14,14),7,0xffe84545.toInt())
            label("直播中  ·  实时 3D 渲染",livePill.x+52,cy,22,night?.ink ?: 0xffffeef0.toInt(),true)
        } else {
            val seek=Box(1022,cy-26,404,52)
            val sx=1030
            val sw=388
            c.fill(Box(sx,cy-3,sw,6),3,0x3cffffff)
            val ratio=if(state.duration>0)(state.elapsed.toDouble()/state.duration).coerceIn(0.0,1.0).toFloat() else 0f
            val px=(sx+sw*ratio).toInt()
            if(px>sx)c.fill(Box(sx,cy-3,px-sx,6),3,accent)
            c.fill(Box(px-7,cy-7,14,14),7,accent)
            hit(SEEK,seek)
        }
        // Bottom grab bar for moving the film/theater plane
        c.fill(Box(678,392,180,8),4,night?.muted ?: 0x80ffffff.toInt())
        for(i in out.indices step 5){
            if(out[i]==state.focus){
                c.fill(Box((out[i+1]+out[i+3])/2-14,out[i+4]-4,28,3),2,night?.accent ?: 0xbfffffff.toInt())
                break
            }
        }
        return out.toIntArray()
    }
    fun drawPlaylist(c:Surface2D,queue:List<Video>,currentId:String,scrollY:Int,
                     edgeMode:EdgeMode=EdgeMode.FADE,focusKey:String="",nightMode:Boolean=false):IntArray {
        // Exact 420x820 logical coordinate system matching PLAYLIST_W x PLAYLIST_H in native/panel_geometry.h
        c.sidePane(edgeMode,nightMode)
        val night=if(nightMode) nightPalette else null
        val white=night?.ink ?: 0xfff2f5f8.toInt()
        val sub=night?.sub ?: 0xffaeb8c6.toInt()
        val mint=night?.accent ?: 0xff8ddbd5.toInt()
        val out=mutableListOf<Int>()
        fun hit(id:Int,b:Box){out.addAll(listOf(id,b.x,b.y,b.r,b.b))}
        fun cut(s:String,w:Int,size:Int,bold:Boolean):String {
            if(c.measure(s,size,bold)<=w)return s
            var low=0;var high=s.length
            while(low<high){val mid=(low+high+1)/2;if(c.measure(s.take(mid)+"…",size,bold)<=w)low=mid else high=mid-1}
            return s.take(low.coerceAtLeast(0))+"…"
        }
        fun lines(raw:String,w:Int,size:Int):List<String> {
            var s=raw.trim()
            val res=mutableListOf<String>()
            while(s.isNotEmpty()&&res.size<2){
                if(c.measure(s,size,true)<=w){res.add(s);break}
                val t=cut(s,w,size,true).removeSuffix("…")
                var len=t.length.coerceAtLeast(1)
                if(len<s.length&&s[len].isLowSurrogate())len++
                res.add(s.take(len).trimEnd())
                s=s.drop(len).trimStart()
            }
            return res
        }

        val back=Box(14,10,118,56)
        c.fill(back,28,0x14ffffff)
        c.icon(Icon.BACK,back.x+24,back.cy,24,white)
        c.text("首页",(back.x+44).toFloat(),back.cy+8f,22,white,false)
        hit(DOCK_HOME,back)

        val title="播放列表"
        c.text(title,210f-c.measure(title,24,true)*.5f,45f,24,white,true)

        val hide=Box(288,10,118,56)
        c.fill(hide,28,0x14ffffff)
        c.icon(Icon.SPLIT,hide.x+24,hide.cy,24,white)
        c.text("收起",(hide.x+44).toFloat(),hide.cy+8f,22,white,false)
        hit(DOCK_TOGGLE_LIST,hide)
        c.fill(Box(10,75,400,1),0,if(edgeMode==EdgeMode.FADE)0x0dffffff else 0x1cffffff)

        val rowPitch=108
        val rowH=104
        val maxScroll=(queue.size*rowPitch-(794-84)).coerceAtLeast(0)
        val sy=scrollY.coerceIn(0,maxScroll)
        val first=(sy/rowPitch).coerceAtLeast(0)
        val last=minOf(queue.size,((sy+710)/rowPitch)+1)
        c.beginClip(Box(0,84,420,710),sy)
        for(i in first until last){
            val v=queue[i]
            val b=Box(10,84+i*rowPitch,400,rowH)
            val active=v.id==currentId
            val focused=focusKey=="row:$i"||focusKey==(5000+i).toString()
            if(active){
                if(nightMode)c.nightSelection(b,22) else {
                    c.fill(b.copy(y=b.y+4),22,0x2e07101d)
                    c.gradient(b,22,0xff2b374b.toInt(),0xff263247.toInt())
                    c.fill(Box(b.x+22,b.y+1,b.w-44,1),1,0x28ffffff)
                }
            } else if(focused){
                c.fill(b,22,0x16ffffff)
            }
            val thumb=Box(b.x+12,b.y+12,144,80)
            val ref=if(v.local)v.id else v.poster
            val shade=when((v.id.hashCode() and Int.MAX_VALUE)%4){
                0->0xff2c4654.toInt();1->0xff44465e.toInt();2->0xff2d5450.toInt();else->0xff4b4a60.toInt()
            }
            c.gradient(thumb,13,shade,0xff1d2734.toInt(),true)
            if(ref.isEmpty()||!c.photo(ref,thumb,13))c.icon(Icon.SCREEN,thumb.cx,thumb.cy,30,0x99ffffff.toInt())
            else if(nightMode)c.fill(thumb,13,NIGHT_COVER_TINT)
            c.edge(thumb,13,0x22ffffff,1f)
            val tx=b.x+168
            val tw=b.w-180
            lines(v.label,tw,20).forEachIndexed { j,s ->
                c.text(cut(s,tw,20,true),(tx).toFloat(),(b.y+32+j*26).toFloat(),20,white,true)
            }
            val meta=if(active)"正在播放" else v.creator.ifEmpty { if(v.local)"本地视频" else "哔哩哔哩" }
            c.text(cut(meta,tw,17,false),tx.toFloat(),(b.y+88).toFloat(),17,if(active)mint else sub,false)
            if(focused)c.fill(Box(b.x+20,b.b-5,28,3),2,mint)
        }
        c.endClip()

        queue.indices.forEach { i ->
            val top=84+i*rowPitch-sy
            val y=maxOf(84,top)
            val bottom=minOf(794,top+rowH)
            if(bottom-y>=48)hit(5000+i,Box(10,y,400,bottom-y))
        }
        // Bottom handle pill
        c.fill(Box(146,804,128,6),3,0x45ffffff)
        return out.toIntArray()
    }
    fun drawSideSettings(c:Surface2D,state:NowPlaying,edgeMode:EdgeMode=EdgeMode.FADE,focusKey:String=""):IntArray {
        c.sidePane(edgeMode,state.nightMode)
        val night=if(state.nightMode) nightPalette else null
        val white=night?.ink ?: 0xfff2f5f8.toInt()
        val sub=night?.sub ?: 0xffaeb8c6.toInt()
        val mint=night?.accent ?: 0xff8ddbd5.toInt()
        val out=mutableListOf<Int>()
        fun hit(id:Int,b:Box){out.addAll(listOf(id,b.x,b.y,b.r,b.b))}
        fun pill(b:Box,label:String,active:Boolean,id:Int,size:Int=19){
            if(active && state.nightMode)c.nightSelection(b,b.h/2)
            else if(active){
                c.gradient(b,b.h/2,0xff2b374b.toInt(),0xff263247.toInt())
                c.fill(Box(b.x+16,b.y+1,b.w-32,1),1,0x28ffffff)
                c.edge(b,b.h/2,0x30ffffff,1f)
            } else {
                c.fill(b,b.h/2,0x14ffffff)
            }
            var text=label
            if(c.measure(text,size,active)>b.w-10)text=text.take(4)
            c.text(text,b.cx-c.measure(text,size,active)*.5f,b.cy+size*.35f,size,if(active)night?.accent ?: white else sub,active)
            if(state.focus==id || focusKey==id.toString())c.fill(Box(b.cx-14,b.b-5,28,3),2,mint)
            hit(id,b)
        }

        c.icon(Icon.SLIDERS,32,38,26,white)
        c.text("播放设置",58f,47f,24,white,true)
        val theme=Box(218,10,56,56)
        c.themeButton(theme,state.nightMode,white)
        if(state.focus==NIGHT_MODE)c.edge(theme,28,mint,2f)
        hit(NIGHT_MODE,theme)
        val hide=Box(288,10,118,56)
        c.fill(hide,28,0x14ffffff)
        c.icon(Icon.SLIDERS,hide.x+24,hide.cy,24,white)
        c.text("收起",(hide.x+44).toFloat(),hide.cy+8f,22,white,false)
        if(state.focus==OPTIONS)c.edge(hide,28,mint,2f)
        hit(OPTIONS,hide)
        c.fill(Box(10,75,400,1),0,if(edgeMode==EdgeMode.FADE)0x0dffffff else 0x1cffffff)

        fun label(text:String,y:Int){c.text(text,14f,y.toFloat(),19,sub,false)}

        label("立体强度",93)
        levels.forEachIndexed { i,name ->
            pill(Box(10+i*102,99,94,40),name,state.strength==i,STRENGTH+i)
        }

        label("估深分辨率",156)
        val dw=(400-(depths.size-1)*11)/depths.size
        depths.forEachIndexed { i,d ->
            pill(Box(10+i*(dw+11),162,dw,40),"$d×${depthHeight(d)}",state.depth==d,d)
        }

        label("片源立体格式",219)
        val stereoLabels=listOf("自动","2D","Full","Half","上下")
        stereoLabels.forEachIndexed { i,name ->
            pill(Box(10+i*81,225,76,40),name,state.stereoFormat==i,STEREO_FORMAT_BASE+i,size=18)
        }

        label("播放倍速",282)
        val rateLabels=listOf("0.5x","1.0x","1.25x","1.5x","2.0x")
        rateLabels.forEachIndexed { i,name ->
            val on=(!state.isLive && abs(state.playbackRate-playbackRates[i])<0.05f) || (state.isLive && i==1)
            pill(Box(10+i*81,288,76,40),name,on,PLAYBACK_RATE_BASE+i,size=18)
        }

        label("B 站弹幕",345)
        val dmLabels=listOf("关闭","1/4","半屏","满屏")
        dmLabels.forEachIndexed { i,name ->
            val on=if(i==0) !state.danmakuEnabled else state.danmakuEnabled && abs(state.danmakuArea-danmakuAreas[i])<0.1f
            pill(Box(10+i*102,351,94,40),name,on,DANMAKU_AREA_BASE+i,size=18)
        }

        label("深度图",408)
        inspection.forEachIndexed { i,name ->
            pill(Box(10+i*137,414,126,40),name,state.inspection==i,INSPECT+i)
        }

        label("运动插帧",471)
        interpLabels.forEachIndexed { i,name ->
            pill(Box(10+i*137,477,126,40),name,state.motionIndex==i,INTERPOLATE+i,size=18)
        }

        label("画质增强 (灰度)",534)
        pill(Box(10,540,126,40),"双层 LDI",state.ldiMode!=0,LDI_MODE)
        pill(Box(147,540,126,40),"动漫优化",state.contentPreset!=0,CONTENT_PRESET)
        pill(Box(284,540,126,40),"HUD 隔离",state.hudMask,HUD_MASK)

        label("字幕",612)
        val capLabels=listOf("关闭","硬字幕","内封")
        capLabels.forEachIndexed { i,name ->
            pill(Box(68+i*117,586,108,40),name,state.captions==i,CAPTIONS+i)
        }

        pill(Box(10,631,108,40),"−10ms",false,AUDIO_OFFSET_LESS,size=18)
        val offText="音画偏移 ${state.audioOffsetMs} ms"
        c.text(offText,210f-c.measure(offText,18,true)*.5f,657f,18,white,true)
        pill(Box(302,631,108,40),"+10ms",false,AUDIO_OFFSET_MORE,size=18)
        label("显示档位",702)
        displayPresets.forEachIndexed { i,p ->
            pill(Box(102+i*158,676,150,40),p.label,state.displayIndex==i,p.action,size=18)
        }
        pill(Box(14,721,392,40),"分辨率与刷新率   ·   ${state.screen} / ${state.hz} Hz",false,SCREEN)
        pill(Box(14,766,392,40),"瞳距与立体舒适度标定",false,CALIBRATE)

        c.fill(Box(146,810,128,6),3,0x45ffffff)
        return out.toIntArray()
    }
    /** Directional navigation moves focus only. A/X activates the focused action. */
    @JvmStatic fun navigate(open:Boolean,current:Int,key:Int,strength:Int):Int {
        val rows=if(open)listOf(listOf(OPTIONS,NIGHT_MODE,HIDE),List(4){STRENGTH+it},depths,
            List(3){INSPECT+it},interpActions,List(3){CAPTIONS+it},displayActions,listOf(SCREEN,CALIBRATE))
            else listOf(listOf(MENU,REWIND,PLAY,FORWARD,FLAT,MAP,OPTIONS))
        val i=rows.indexOfFirst {current in it}
        if(i<0)return if(open) STRENGTH+strength.coerceIn(0,3) else PLAY
        if(key !in 6..9)return current
        val j=rows[i].indexOf(current)
        if(key==6||key==7)return rows[i][(j+if(key==6)-1 else 1).coerceIn(0,rows[i].lastIndex)]
        val other=rows[(i+if(key==8)-1 else 1).coerceIn(0,rows.lastIndex)]
        return other[((j+.5f)*other.size/rows[i].size).toInt().coerceIn(0,other.lastIndex)]
    }
    @JvmStatic @JvmOverloads fun navigate(open:Boolean,current:Int,key:Int,strength:Int,theater:Boolean,localDecoder:Boolean=false):Int {
        if(!theater)return navigate(open,current,key,strength)
        val rows=if(open)listOf(listOf(NIGHT_MODE,OPTIONS),List(4){STRENGTH+it},depths,
            List(5){STEREO_FORMAT_BASE+it},List(5){PLAYBACK_RATE_BASE+it},List(4){DANMAKU_AREA_BASE+it},
            List(3){INSPECT+it},interpActions,listOf(LDI_MODE,CONTENT_PRESET,HUD_MASK),List(3){CAPTIONS+it},
            listOf(AUDIO_OFFSET_LESS,AUDIO_OFFSET_MORE),displayActions,listOf(SCREEN),listOf(CALIBRATE))
            else listOf(listOf(DOCK_HOME,DOCK_TOGGLE_LIST,DOCK_EDGE_GLASS,DOCK_EDGE_FADE,
                DOCK_PASSTHROUGH,DOCK_LOCAL,FLAT,if(localDecoder)DOCK_DECODER else DOCK_DANMAKU,MAP,OPTIONS,DOCK_FOCUS,PLAY))
        val i=rows.indexOfFirst {current in it}
        if(i<0)return if(open) STRENGTH+strength.coerceIn(0,3) else PLAY
        if(key !in 6..9)return current
        val j=rows[i].indexOf(current)
        if(key==6||key==7)return rows[i][(j+if(key==6)-1 else 1).coerceIn(0,rows[i].lastIndex)]
        val other=rows[(i+if(key==8)-1 else 1).coerceIn(0,rows.lastIndex)]
        return other[((j+.5f)*other.size/rows[i].size).toInt().coerceIn(0,other.lastIndex)]
    }
}

private fun Surface2D.themeButton(b:Box,nightMode:Boolean,color:Int) {
    fill(b,b.h/2,0x14ffffff)
    val label=if(nightMode)"浅色模式" else "夜间模式"
    val compact=b.w==b.h
    icon(if(nightMode)Icon.SUN else Icon.MOON,if(compact)b.cx else b.x+32,b.cy,28,color)
    if(!compact)text(label,b.x+56f,b.cy+8f,24,color,false)
}

private fun Surface2D.sidePane(edgeMode:EdgeMode,nightMode:Boolean) {
    val frame=Box(0,0,420,820)
    if(nightMode)nightGlass(frame,28,edgeMode==EdgeMode.GLASS) else backdropDarkPane(frame,edgeMode)
}

private fun Surface2D.nightGlass(b:Box,rad:Int,strong:Boolean) {
    // Limit light from the underlying video to preserve text contrast on bright frames.
    gradient(b,rad,if(strong)0xf3111e30.toInt() else 0xe0101c2c.toInt(),
        if(strong)0xf609121f.toInt() else 0xe909111d.toInt())
    edge(b,rad,if(strong)nightPalette.stroke else 0x264f7290,1.4f)
}

private fun Surface2D.nightSelection(b:Box,rad:Int) {
    fill(b,rad,nightPalette.selected)
    edge(b,rad,nightPalette.selectedStroke,1.35f)
}

private fun Surface2D.veil(b:Box,active:Boolean,nightMode:Boolean,track:Int=0,useLens:Boolean=true) {
    val rad=b.h/2
    if(!active)return
    // The native glass lens adds white glare, so draw night selections directly.
    if(nightMode)return nightSelection(b,rad)
    if(useLens && lens(b,track))return
    // visionOS-style selection. The fill stays neutral so album art can show
    // through the control without inheriting the old blue/teal tint.
    gradient(b,rad,0x3cffffff,0x16ffffff)
    glow(b,rad,b.x+b.w/5,b.y-10,b.w.coerceAtLeast(100)/2,0x28ffffff)
    glow(b,rad,b.r-12,b.b+4,b.w/3,0x12ffffff)
    edge(b,rad,0x70f5f7fa,1.35f)
    edge(b.inset(3),rad-3,0x16ffffff,1f)
}

private fun Surface2D.smoke(b:Box,rad:Int,nightMode:Boolean,strong:Boolean=false) {
    if(nightMode)return nightGlass(b,rad,strong)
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
    private val night=if(s.nightMode) nightPalette else null
    private val white=night?.ink ?: 0xfff7f8fb.toInt()
    private val label=night?.sub ?: 0xc6d0d6dd.toInt()
    private val accent=night?.accent ?: white
    private fun hit(id:Int,b:Box){
        regions.addAll(listOf(id,b.x,b.y,b.r,b.b))
        if(s.focus==id)c.fill(Box(b.cx-14,b.b-4,28,3),2,night?.accent ?: 0xbfffffff.toInt())
    }
    private fun mid(text:String,x:Int,y:Int,size:Int,col:Int=white,bold:Boolean=false) {
        c.text(text,x-c.measure(text,size,bold)*.5f,y+size*.344f,size,col,bold)
    }
    private fun pict(id:Int,icon:Icon,cx:Int,cy:Int,size:Int,color:Int=white,area:Int=90){
        val b=Box(cx-area/2,cy-area/2,area,area)
        c.veil(b.inset(4),id==Cinema.MAP && s.inspection!=0,s.nightMode)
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
        val sign=if(forward)1f else -1f
        c.path(FloatArray(72){ i ->
            val a=-PI/2+((i/2)/35.0)*(PI*1.8)
            if(i%2==0)cx+sign*(25*cos(a)).toFloat() else cy+(25*sin(a)).toFloat()
        },white,3.8f)
        c.path(floatArrayOf(cx-9*sign,cy-35f,cx+1*sign,cy-25f,cx-9*sign,cy-15f),white,3.8f)
        mid(if (forward) "10" else "5",cx,cy+2,22,white,true)
        hit(if(forward)Cinema.FORWARD else Cinema.REWIND,Box(cx-47,cy-46,94,94))
    }
    private fun transport(){
        val b=Box(95,194,1346,250)
        c.smoke(b,85,s.nightMode)
        val y=285
        pict(Cinema.MENU,Icon.BACK,165,y,39,white,76)
        val name=fit(s.title.ifBlank{"PiliVR"},335,36,true)
        c.text(name,221f,298f,36,white,true)
        skip(635,y,false)
        skip(901,y,true)
        val play=Box(709,y-59,118,118)
        c.veil(play.inset(3),s.paused||s.ended,s.nightMode)
        if(s.paused || s.ended)c.icon(if(s.ended)Icon.RELOAD else Icon.PLAY,769,y,59,accent)
        else for (dx in listOf(-11,11)) c.fill(Box(768+dx-6,y-25,12,50),5,white)
        hit(Cinema.PLAY,play)
        val mode=Box(1020,y-40,120,80)
        c.veil(mode,s.strength>0,s.nightMode)
        mid(if(s.strength>0)"3D" else "2D",mode.cx,y,35,if(s.strength>0)accent else white,true)
        hit(Cinema.FLAT,mode)
        pict(Cinema.MAP,Icon.DEPTH,1216,y,47,if(s.inspection!=0)accent else label)
        pict(Cinema.OPTIONS,Icon.SLIDERS,1335,y,47)
        val t=s.elapsed.coerceAtLeast(0)
        val x=Cinema.L+((Cinema.R-Cinema.L)*(if(s.duration>0)t.toDouble()/s.duration else 0.0).coerceIn(0.0,1.0)).roundToInt()
        val sy=386
        mid(duration(t/1000),211,sy,25)
        mid(if(s.duration>0)duration(s.duration/1000) else "–:––",1325,sy,25,label)
        c.fill(Box(Cinema.L,sy-4,Cinema.R-Cinema.L,8),4,0x4affffff)
        if(x>Cinema.L)c.fill(Box(Cinema.L,sy-4,x-Cinema.L,8),4,accent)
        val r=if(s.seeking)16 else 11
        c.fill(Box(x-r-6,sy-r-6,2*r+12,2*r+12),r+6,0x24ffffff)
        c.fill(Box(x-r,sy-r,2*r,2*r),r,accent)
        if(s.duration>0)hit(Cinema.SEEK,Box(Cinema.L-24,sy-34,Cinema.R-Cinema.L+48,68))
        c.fill(Box(678,484,180,10),5,night?.muted ?: 0x9affffff.toInt())
        if(s.message.isNotEmpty()){
            val text=fit(s.message,1000,28,false)
            val w=(c.measure(text,28,false)+88).toInt()
            val m=Box(768-w/2,79,w,78)
            c.smoke(m,39,s.nightMode,strong=true)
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
            if(selected)c.veil(cell.copy(x=cell.x+6,w=cell.w-12),true,s.nightMode,y)
            mid(v,cell.cx,y,27,if(selected)accent else night?.sub ?: 0xddffffff.toInt(),selected)
            hit(actions[i],cell)
        }
    }
    private fun settings(){
        val card=Box(221,25,1094,590)
        c.smoke(card,52,s.nightMode,strong=true)
        pict(Cinema.OPTIONS,Icon.BACK,306,88,38,white,74)
        c.text("播放设置",361f,102f,41,white,true)
        val theme=Box(575,59,180,58)
        c.themeButton(theme,s.nightMode,white)
        hit(Cinema.NIGHT_MODE,theme)
        c.text("单眼 ${s.screen}    ·    ${s.hz} Hz",857f,97f,25,label,false)
        pict(Cinema.HIDE,Icon.CLOSE,1230,88,36,label,74)
        for(yy in 130..514 step 64)c.fill(Box(284,yy,968,1),0,0x22e7edf2)
        row(162,"立体强度",Icon.EYE,Cinema.levels,s.strength,List(4){Cinema.STRENGTH+it})
        row(226,"估深分辨率",Icon.LAYERS,Cinema.depths.map{"$it×${Cinema.depthHeight(it)}"},Cinema.depths.indexOf(s.depth),Cinema.depths)
        row(290,"深度图",Icon.DEPTH,Cinema.inspection,s.inspection,List(3){Cinema.INSPECT+it})
        row(354,"运动插帧",Icon.LAYERS,Cinema.interpLabels,s.motionIndex,Cinema.interpActions)
        row(418,"字幕处理",Icon.LAYERS,
            listOf("关闭",if(s.interpolate)"需关插帧" else "硬字幕保护","内封首轨"),
            s.captions,List(3){Cinema.CAPTIONS+it})
        row(482,"显示档位",Icon.SCREEN,Cinema.displayLabels,s.displayIndex,Cinema.displayActions)
        for(i in 0..1){
            val b=Box(278+i*504,519,475,76)
            val icon=if(i==0)Icon.SCREEN else Icon.AIM
            c.icon(icon,b.x+37,b.cy,34,label)
            c.text(if(i==0)"分辨率与刷新率" else "瞳距与标定",b.x+76f,b.cy+10f,28,white,true)
            c.icon(Icon.NEXT,b.r-34,b.cy,26,night?.sub ?: SUB)
            hit(if(i==0)Cinema.SCREEN else Cinema.CALIBRATE,b)
        }
    }
    fun render():IntArray{
        if(s.expanded)settings() else transport()
        return regions.toIntArray()
    }
}
