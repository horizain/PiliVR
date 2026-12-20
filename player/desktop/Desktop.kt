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
    var last:Video?=null
    var stereo=false
    var start=0L
    var action:Action?=null
    override fun files()=locals
    override fun options()=option
    override fun redraw() {}
    override fun background(task:()->Unit)=task()
    override fun later(ms:Long,task:()->Unit){if(ms==0L) task()}
    override fun act(action: Action,value: Int) {
        this.action=action
        when(action){
            Action.QUALITY -> option=option.copy(depth=value,level=option.level.coerceAtLeast(1))
            Action.LEVEL -> option=option.copy(level=value)
            Action.SPACE_DEPTH -> option=option.copy(spaceDepth=value)
            else -> {}
        }
        redraw()
    }
    override fun start(item:Video,tracks:Tracks?,stereo:Boolean,startMs:Long) {
        last=item;this.stereo=stereo;start=startMs
        redraw()
    }
    fun paint(width:Int=1536,source:(String)->BufferedImage?=photos::get):BufferedImage {
        val a=AwtSurface(source,width)
        try {ui.draw(a)} finally {a.close()}
        return a.image
    }
}

private class Preview:DeskHost(Bili()) {
    private val pool=Executors.newFixedThreadPool(5)
    private var hover:Hit?=null
    private val view=object:JPanel(){
        override fun paintComponent(graphics:Graphics) {
            super.paintComponent(graphics)
            val g=graphics.create() as Graphics2D
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BILINEAR)
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
            val scale=minOf(width/1536.0,height/1152.0)
            g.translate((width-1536*scale)/2,(height-1152*scale)/2)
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
    private fun hit(e:MouseEvent):Hit? {
        val size=minOf(view.width/1536.0,view.height/1152.0)
        val x=(e.x-view.width/2)/size+768
        val y=(e.y-view.height/2)/size+576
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
            Action.QUALITY,Action.LEVEL -> {}
            else -> ui.hint("请在 PICO 上使用这项功能")
        }
    }
    fun run() {
        view.preferredSize=Dimension(1280,720)
        view.background=Color(6,15,25)
        view.isFocusable=true
        view.addMouseWheelListener {e -> ui.scroll((e.preciseWheelRotation*94).toInt())}
        view.addMouseListener(object:MouseAdapter() {
            override fun mousePressed(e:MouseEvent) {
                if (SwingUtilities.isRightMouseButton(e)) ui.back()
                else hit(e)?.let {
                    if (it.key=="createQR") ui.hint("桌面预览仅限游客，登录请在 PICO 上进行")
                    else ui.click(it.id)
                }
                view.requestFocusInWindow()
            }
            override fun mouseExited(e:MouseEvent) {hover=null;redraw()}
        })
        view.addMouseMotionListener(object:MouseMotionAdapter() {
            override fun mouseMoved(e:MouseEvent) {
                val next=hit(e)
                if (hover?.id!=next?.id){hover=next;redraw()}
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
                    KeyEvent.VK_BACK_SPACE -> if (ui.page.route==Route.SEARCH) ui.type(ui.page.query.dropLast(1)) else ui.back()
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
        SwingUtilities.invokeLater { Preview().run() }
    }
}

