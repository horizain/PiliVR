package dev.pilivr.zipplayer

import java.awt.Color
import java.awt.Dimension
import java.awt.Graphics
import java.awt.Graphics2D
import java.awt.RenderingHints
import java.awt.event.*
import java.awt.image.BufferedImage
import java.util.concurrent.Executors
import javax.swing.*
import kotlin.system.exitProcess

class Memory:Preferences {
    val map=mutableMapOf<String,String>()
    override fun get(key:String)=map[key].orEmpty()
    override fun put(key:String,value:String) {map[key]=value}
}

open class DeskHost(api: Catalogue, val memory:Memory=Memory()): PortalHost {
    val ui=Portal(this,api,Shelf(memory))
    var option=Options()
    val photos=Thumbnails()
    var locals=listOf(Video("demo","1080P 测试片","PiliVR",duration=12))
    var folders=listOf<LocalFolder>()
    var last:Video?=null
    var stereo=false
    var start=0L
    var lastTracks:Tracks?=null
    var action:Action?=null
    override fun files()=locals
    override fun localFolders()=folders
    override fun options()=option
    override fun redraw() {}
    private val delayed=java.util.ArrayDeque<()->Unit>()
    override fun background(task:()->Unit)=task()
    override fun later(ms:Long,task:()->Unit){if(ms==0L) task() else delayed.addLast(task)}
    fun flushDelayed() {
        val pending=delayed.toList()
        delayed.clear()
        pending.forEach { it() }
    }
    override fun act(action: Action,value: Int) {
        this.action=action
        when(action){
            Action.DISPLAY_PRESET -> Cinema.displayPreset(value)?.let {
                option=option.copy(eye=it.eye,playbackHz=it.hz)
            }
            Action.QUALITY -> option=option.copy(depth=value,level=option.level.coerceAtLeast(1))
            Action.LEVEL -> option=option.copy(level=value)
            Action.SPACE_DEPTH -> option=option.copy(spaceDepth=value)
            Action.INTERPOLATE -> option=option.copy(interpolate=!option.interpolate||!option.ecoMotion,
                ecoMotion=option.interpolate&&!option.ecoMotion)
            Action.CURVED_SCREEN -> option=option.copy(curvedScreen=value!=0)
            Action.HEAD_PARALLAX -> option=option.copy(headParallax=value!=0)
            Action.DECOUPLED_DEPTH -> option=option.copy(decoupledDepth=value!=0)
            Action.LDI_MODE -> option=option.copy(ldiMode=if(value!=0) 1 else 0)
            Action.CONTENT_PRESET -> option=option.copy(contentPreset=if(value!=0) 1 else 0)
            Action.HUD_MASK -> option=option.copy(hudMask=value!=0)
            Action.EDGE_MODE -> option=option.copy(edgeMode=EdgeMode.fromCode(value))
            Action.FADE_STRENGTH -> option=option.copy(fadeStrength=value/100f)
            Action.PLAYBACK_RATE -> option=option.copy(playbackRate=value/100f)
            Action.AUTO_NEXT -> option=option.copy(autoNext=value!=0)
            Action.DANMAKU_CONFIG -> option=option.copy(danmakuEnabled=ui.shelf.danmakuEnabled,
                danmakuArea=ui.shelf.danmakuArea,danmakuFontScale=ui.shelf.danmakuFontScale,
                danmakuAlpha=ui.shelf.danmakuAlpha,danmakuSpeed=ui.shelf.danmakuSpeed)
            Action.STEREO_FORMAT -> option=option.copy(stereoFormat=value)
            Action.AUDIO_OFFSET -> option=option.copy(audioOffsetMs=value)
            Action.IPD_PRESET -> {
                val sys=if(option.systemIpdTenths>0) option.systemIpdTenths else 640
                when(value){
                    0 -> option=option.copy(baseline=(Math.round(sys*0.85f/5f)*5).coerceIn(580,720),convBias=-2)
                    2 -> option=option.copy(baseline=(Math.round(sys*1.10f/5f)*5).coerceIn(580,720),convBias=1)
                    else -> option=option.copy(baseline=0,convBias=0)
                }
            }
            Action.CONV_BIAS -> option=option.copy(convBias=value.coerceIn(-3,3))
            Action.IPD_SYSTEM -> Unit
            Action.TOGGLE_DUAL -> option=option.copy(dualPane=value!=0,playlistOpen=value!=0,dockVisible=true,
                settingsOpen=if(value==0) false else option.settingsOpen)
            Action.TOGGLE_PLAYLIST -> option=option.copy(playlistOpen=value!=0)
            Action.TOGGLE_DOCK -> option=option.copy(dockVisible=value!=0)
            Action.TOGGLE_SETTINGS -> option=option.copy(settingsOpen=value!=0)
            Action.FOCUS_MODE -> option=option.copy(dockVisible=value==0)
            Action.RESCAN_FOLDERS,Action.REMOVE_FOLDER -> {}
            else -> {}
        }
        redraw()
    }
    override fun start(item:Video,tracks:Tracks?,stereo:Boolean,startMs:Long) {
        last=item;lastTracks=tracks;this.stereo=stereo;start=startMs
        redraw()
    }
    fun paint(width:Int=1536,source:(String)->BufferedImage?=photos::get):BufferedImage {
        val a=AwtSurface(source,width)
        try {ui.draw(a)} finally {a.close()}
        return a.image
    }
    fun paintPlaylist(width:Int=420,source:(String)->BufferedImage?=photos::get):Pair<BufferedImage,IntArray> {
        val a=AwtSurface(source,width,420,820,width*820/420)
        val hits=try {
            val t=ui.theater
            Cinema.drawPlaylist(a,t.queue,t.currentId,t.playlistScrollY,ui.shelf.edgeMode,
                nightMode=ui.shelf.nightMode)
        } finally {a.close()}
        return a.image to hits
    }
    fun paintSideSettings(state:NowPlaying,width:Int=420,source:(String)->BufferedImage?=photos::get):Pair<BufferedImage,IntArray> {
        val a=AwtSurface(source,width,420,820,width*820/420)
        val hits=try { Cinema.drawSideSettings(a,state,ui.shelf.edgeMode) } finally {a.close()}
        return a.image to hits
    }
    fun paintDock(state:NowPlaying,width:Int=1536,source:(String)->BufferedImage?=photos::get):Pair<BufferedImage,IntArray> {
        val a=AwtSurface(source,width,1536,640,width*640/1536)
        val hits=try { Cinema.drawDock(a,state) } finally {a.close()}
        return a.image to hits
    }
}

private class Preview:DeskHost(Bili()) {
    private val pool=Executors.newFixedThreadPool(5)
    private var hover:Hit?=null
    private var dragId:Int?=null
    private val view=object:JPanel(){
        override fun paintComponent(graphics:Graphics) {
            super.paintComponent(graphics)
            val g=graphics.create() as Graphics2D
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR)
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
            val scale=minOf(width/1536.0,height/1344.0)
            g.translate((width-1536*scale)/2,(height-1344*scale)/2)
            g.scale(scale,scale)
            val image=this@Preview.paint { photos.load(it,this@Preview) }
            g.drawImage(image,0,0,null)
            hover?.takeIf { h -> this@Preview.ui.targets.any { it.id==h.id } }?.let {
                val b=it.box
                g.color=Color(0x1d77f5dd,true)
                g.fillRoundRect(b.x,b.y,b.w,b.h,34,34)
                g.color=Color(MINT,true)
                g.stroke=java.awt.BasicStroke(3.5f)
                g.drawRoundRect(b.x,b.y,b.w,b.h,34,34)
            }
            g.dispose()
        }
    }
    private val frame=JFrame("PiliVR    ·    桌面布局预览    /    游客浏览    ·    Esc 返回")
    private fun logicalX(e:MouseEvent):Int {
        val size=minOf(view.width/1536.0,view.height/1344.0)
        return Math.round(((e.x-view.width/2)/size+768).toFloat())
    }
    private fun hit(e:MouseEvent):Hit? {
        val size=minOf(view.width/1536.0,view.height/1344.0)
        val x=(e.x-view.width/2)/size+768
        val y=(e.y-view.height/2)/size+672
        return ui.targets.firstOrNull {x>=it.box.x && x<it.box.r && y>=it.box.y && y<it.box.b}
    }
    override fun redraw(){ view.repaint() }
    override fun background(task:()->Unit){pool.execute(task)}
    override fun later(ms:Long,task:()->Unit) {
        if(ms==0L) SwingUtilities.invokeLater {task()}
        else SwingUtilities.invokeLater {Timer(ms.toInt()){ task() }.apply { isRepeats=false;start() }}
    }
    override fun start(item:Video,tracks:Tracks?,stereo:Boolean,startMs:Long) {
        super.start(item,tracks,stereo,startMs)
        ui.hint(if(tracks==null) "本地视频请在 PICO 上播放" else
            "已取得 ${tracks.width} × ${tracks.height} ${tracks.codec}   ·   立体播放请使用 PICO")
    }
    override fun act(action:Action,value:Int){
        super.act(action,value)
        when(action) {
            Action.KEYBOARD -> JOptionPane.showInputDialog(frame,"输入关键词或 BV 号",ui.page.query)?.let {ui.type(it)}
            Action.EXIT -> frame.dispose()
            Action.QUALITY,Action.LEVEL,Action.SPACE_DEPTH,Action.INTERPOLATE,Action.EDGE_MODE,Action.FADE_STRENGTH,
            Action.STEREO_FORMAT,Action.AUDIO_OFFSET,Action.TOGGLE_DUAL,Action.TOGGLE_PLAYLIST,
            Action.TOGGLE_DOCK,Action.TOGGLE_SETTINGS,Action.RESCAN_FOLDERS,Action.REMOVE_FOLDER,
            Action.FOCUS_MODE,Action.PLAYBACK_RATE,Action.AUTO_NEXT,Action.DANMAKU_CONFIG,
            Action.IPD_PRESET,Action.CONV_BIAS,Action.IPD_SYSTEM,
            Action.CURVED_SCREEN,Action.HEAD_PARALLAX,Action.DECOUPLED_DEPTH,Action.LDI_MODE,
            Action.CONTENT_PRESET,Action.HUD_MASK -> {}
            else -> ui.hint("请在 PICO 上使用这项功能")
        }
    }
    fun run() {
        view.preferredSize=Dimension(1280,1200)
        view.background=Color(6,15,25)
        view.isFocusable=true
        view.addMouseWheelListener {e ->
            if (ui.theater.active && ui.theater.playlistOpen && !ui.active)
                ui.scrollPlaylist((e.preciseWheelRotation * 84).toInt())
            else ui.scroll((e.preciseWheelRotation * 94).toInt())
        }
        view.addMouseListener(object:MouseAdapter() {
            override fun mousePressed(e:MouseEvent) {
                if (SwingUtilities.isRightMouseButton(e)) ui.back()
                else {
                    val target=hit(e)
                    if (target!=null && (target.key=="spaceDepth" || target.key=="fadeStrength")) {
                        dragId=target.id
                        ui.drag(target.id,logicalX(e),0)
                    } else target?.let {
                        if (it.key=="createQR") ui.hint("桌面预览仅限游客，登录请在 PICO 上进行")
                        else ui.click(it.id)
                    }
                }
                view.requestFocusInWindow()
            }
            override fun mouseReleased(e:MouseEvent) {
                dragId?.let { ui.drag(it,logicalX(e),2) }
                dragId=null
            }
            override fun mouseExited(e:MouseEvent) {if(dragId==null){hover=null;redraw()}}
        })
        view.addMouseMotionListener(object:MouseMotionAdapter() {
            override fun mouseMoved(e:MouseEvent) {
                val next=hit(e)
                if (hover?.id!=next?.id){hover=next;redraw()}
            }
            override fun mouseDragged(e:MouseEvent) {
                dragId?.let { ui.drag(it,logicalX(e),1) }
            }
        })
        view.addKeyListener(object:KeyAdapter(){
            override fun keyPressed(e:KeyEvent) {
                when(e.keyCode) {
                    KeyEvent.VK_ESCAPE -> ui.back()
                    KeyEvent.VK_LEFT -> ui.key(6)
                    KeyEvent.VK_RIGHT -> ui.key(7)
                    KeyEvent.VK_UP -> ui.key(8)
                    KeyEvent.VK_DOWN -> ui.key(9)
                    KeyEvent.VK_ENTER -> when(ui.page.route) {
                        Route.SEARCH -> ui.search(ui.page.query)
                        Route.ACCOUNT -> ui.hint("登录请在 PICO 上进行")
                        else -> ui.key(5)
                    }
                    KeyEvent.VK_BACK_SPACE -> if (ui.page.route==Route.SEARCH) {
                        val q=ui.page.query
                        if (q.isNotEmpty()) ui.type(q.substring(0,q.offsetByCodePoints(q.length,-1)))
                    } else ui.back()
                    KeyEvent.VK_PAGE_DOWN -> ui.more(1)
                    KeyEvent.VK_PAGE_UP -> ui.more(-1)
                }
            }
            override fun keyTyped(e:KeyEvent) {
                if(ui.page.route==Route.SEARCH && !e.keyChar.isISOControl()) ui.type(ui.page.query+e.keyChar)
            }
        })
        frame.defaultCloseOperation=WindowConstants.DISPOSE_ON_CLOSE
        frame.addWindowListener(object:WindowAdapter(){
            override fun windowClosed(e:WindowEvent) {
                ui.close()
                pool.shutdownNow()
                exitProcess(0)
            }
        })
        frame.contentPane=view
        frame.pack()
        frame.setLocationRelativeTo(null)
        frame.isVisible=true
        view.requestFocusInWindow()
        ui.show(false)
    }
}

object Desktop {
    @JvmStatic fun main(args:Array<String>) {
        Cinema.configureDepths(true)
        SwingUtilities.invokeLater { Preview().run() }
    }
}

