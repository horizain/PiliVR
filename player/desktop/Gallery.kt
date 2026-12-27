package dev.pilivr.zipplayer

import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.GradientPaint
import java.awt.GraphicsEnvironment
import java.awt.RenderingHints
import java.awt.font.TextLayout
import java.awt.geom.AffineTransform
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.abs
import kotlin.math.roundToInt

/** Network-free test contact points for layouts that require a member or hardware. */
object Gallery {
    private fun poster(seed:Int):BufferedImage {
        val bmp=BufferedImage(640,360,BufferedImage.TYPE_INT_RGB)
        val g=bmp.createGraphics()
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
        val palettes=listOf(
            Triple(0xff4f7396.toInt(),0xffd9b48f.toInt(),0xff2b3b4c.toInt()),
            Triple(0xff2d6a73.toInt(),0xff9fd3c7.toInt(),0xff163f47.toInt()),
            Triple(0xff5b4b7a.toInt(),0xffe39d8a.toInt(),0xff2c253f.toInt()),
            Triple(0xff355c7d.toInt(),0xffc06c84.toInt(),0xff1d2d3d.toInt()),
            Triple(0xff4b6b3a.toInt(),0xffe3cf8a.toInt(),0xff243b22.toInt())
        )
        val (top,bottom,ridge)=palettes[abs(seed)%palettes.size]
        g.paint=GradientPaint(0f,0f,Color(top),0f,360f,Color(bottom))
        g.fillRect(0,0,640,360)
        g.color=Color(0x30ffffff,true)
        g.fillOval(440-seed%80,48+seed%30,110,110)
        fun mountains(baseY:Int,amp:Int,phase:Int,color:Int) {
            g.color=Color(color)
            val ptsX=IntArray(13){it*64-32}
            val ptsY=IntArray(13){baseY-((it*37+phase*53)%amp)}
            g.fillPolygon(ptsX,ptsY,ptsX.size)
        }
        mountains(280,110,seed+1,ridge and 0xffffff or 0x55000000)
        mountains(330,80,seed+4,0xff1e2833.toInt())
        g.dispose()
        return bmp
    }

    private fun theaterFrame(h:DeskHost,film:BufferedImage?,dual:Boolean,playlistOpen:Boolean):BufferedImage {
        val comp=BufferedImage(2200,1140,BufferedImage.TYPE_INT_RGB)
        val cg=comp.createGraphics()
        cg.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
        cg.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BICUBIC)
        val lakeFile=File("assets/dusk-lake.png")
        if(lakeFile.isFile){
            val lake=ImageIO.read(lakeFile)
            cg.drawImage(lake,0,0,2200,1140,lake.width/6,lake.height/5,lake.width*5/6,lake.height*7/8,null)
        } else {
            cg.color=Color(14,24,38)
            cg.fillRect(0,0,2200,1140)
        }
        val filmX=470
        val filmY=72
        val filmW=1260
        val filmH=709
        val demoFile=File("build/demo-thumbnail.png")
        val frameImg=if(demoFile.isFile) ImageIO.read(demoFile) else film
        if(frameImg!=null){
            cg.drawImage(frameImg,filmX,filmY,filmW,filmH,null)
        } else {
            cg.color=Color(24,34,48)
            cg.fillRoundRect(filmX,filmY,filmW,filmH,24,24)
        }
        drawDanmakuPreview(cg,filmX,filmY,filmW,filmH,h)
        val st=NowPlaying(h.ui.theater.let{q->q.queue.firstOrNull{it.id==q.currentId}?.title ?: "正在播放"},342000,1280000,
            false,false,false,"",h.option.depth,2,0,2400,90,1920,1080,false,
            screenWidth=h.option.width,screenDistance=h.option.distance,spaceDepth=h.option.spaceDepth,
            interpolate=h.option.interpolate,edgeMode=h.ui.shelf.edgeMode.code,fadeStrength=h.ui.shelf.fadeStrength,
            playlistOpen=playlistOpen,stereoFormat=h.ui.shelf.stereoFormat,audioOffsetMs=h.ui.shelf.audioOffsetMs,
            playbackRate=h.ui.shelf.playbackRate,danmakuEnabled=h.ui.shelf.danmakuEnabled,
            danmakuArea=h.ui.shelf.danmakuArea,nightMode=h.ui.shelf.nightMode,
            isLive=h.ui.theater.let{q->q.queue.firstOrNull{it.id==q.currentId}?.isLive ?: false})
        if(dual){
            val (plImg,_)=h.paintPlaylist(420)
            cg.drawImage(plImg,79,72,363,709,null)
            plImg.flush()
            val (ssImg,_)=h.paintSideSettings(st,420)
            cg.drawImage(ssImg,1758,72,363,709,null)
            ssImg.flush()
        }
        val (dockImg,_)=h.paintDock(st,1536)
        cg.drawImage(dockImg,470,650,1260,525,null)
        dockImg.flush()
        cg.dispose()
        return comp
    }

    private fun cjkFont():Font {
        val env=GraphicsEnvironment.getLocalGraphicsEnvironment().availableFontFamilyNames.toSet()
        for (name in listOf("Microsoft YaHei","Noto Sans CJK SC","WenQuanYi Micro Hei","Droid Sans Fallback","PingFang SC",Font.SANS_SERIF)) {
            if (name==Font.SANS_SERIF || name in env) {
                val f=Font(name,Font.BOLD,24)
                if (f.canDisplay('A') && f.canDisplay('中')) return f
            }
        }
        return Font(Font.SANS_SERIF,Font.BOLD,24)
    }

    private fun drawDanmakuPreview(cg:java.awt.Graphics2D,filmX:Int,filmY:Int,filmW:Int,filmH:Int,h:DeskHost) {
        val base=cjkFont()
        val shelf=h.ui.shelf
        val config=DanmakuConfig(enabled=true,area=maxOf(shelf.danmakuArea,0.75f),
            fontScale=shelf.danmakuFontScale,alpha=maxOf(shelf.danmakuAlpha,0.95f),speed=shelf.danmakuSpeed)
        val engine=DanmakuEngine()
        engine.loadSegment(0,DanmakuEngine.previewSamples())
        val items=engine.step(342_500L,filmW,filmH,config) { text,px ->
            base.deriveFont(Font.BOLD,px).getStringBounds(text,cg.fontRenderContext).width.toFloat()
        }
        val overlay=cg.create() as java.awt.Graphics2D
        try {
            overlay.clipRect(filmX,filmY,filmW,filmH)
            overlay.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
            overlay.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON)
            overlay.setRenderingHint(RenderingHints.KEY_FRACTIONALMETRICS,RenderingHints.VALUE_FRACTIONALMETRICS_ON)
            for (a in items) {
                val font=base.deriveFont(Font.BOLD,a.fontPx)
                val at=AffineTransform.getTranslateInstance((filmX+a.x).toDouble(),(filmY+a.y).toDouble())
                val shape=TextLayout(a.item.text,font,overlay.fontRenderContext).getOutline(at)
                val alpha=((a.alpha.coerceIn(0f,1f))*255f).roundToInt().coerceIn(0,255)
                overlay.stroke=BasicStroke((a.fontPx*0.13f).coerceIn(2.5f,4.5f),BasicStroke.CAP_ROUND,BasicStroke.JOIN_ROUND)
                overlay.color=Color(alpha shl 24,true)
                overlay.draw(shape)
                overlay.color=Color(alpha shl 24 or (a.item.color and 0xffffff),true)
                overlay.fill(shape)
            }
        } finally {
            overlay.dispose()
        }
    }

    private fun calibrationPreview():BufferedImage {
        val bmp=BufferedImage(1536,640,BufferedImage.TYPE_INT_RGB)
        val g=bmp.createGraphics()
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON)
        g.setRenderingHint(RenderingHints.KEY_FRACTIONALMETRICS,RenderingHints.VALUE_FRACTIONALMETRICS_ON)
        val base=cjkFont()
        val ink=Color(0xfafafa)
        val dimText=Color(0xd2,0xd8,0xe2)
        val mint=Color(0x74f4dc)
        val amber=Color(0xffbb5d)
        fun box(x:Int,y:Int,w:Int,h:Int,r:Int,c:Color) { g.color=c;g.fillRoundRect(x,y,w,h,r,r) }
        fun text(s:String,x:Float,y:Float,size:Int,c:Color,bold:Boolean=false,cx:Float?=null) {
            val f=base.deriveFont(if(bold) Font.BOLD else Font.PLAIN,size.toFloat())
            g.font=f;g.color=c
            val tx=if(cx!=null) cx-g.fontMetrics.stringWidth(s)/2f else x
            g.drawString(s,tx,y)
        }
        box(0,0,1536,640,0,Color(0x1b2531))
        box(40,10,1456,620,40,Color(13,20,28,242))
        box(76,32,8,42,4,mint)
        text("瞳距与立体舒适度标定",98f,64f,38,ink,true)
        text("双眼注视中央十字：青/橙竖线对齐且左右深浅环清晰无重影即最佳",98f,98f,23,dimText)
        box(1150,30,310,60,28,Color(0x2e74f4dc,true))
        text("✓ 0.58° 舒适融合区",0f,67f,25,mint,true,1305f)
        box(76,112,1384,2,1,Color(0x24ffffff,true))
        box(486,130,2,368,1,Color(0x20ffffff,true))
        box(1044,130,2,368,1,Color(0x20ffffff,true))

        fun calBtn(label:String,x:Int,y:Int,w:Int,h:Int,on:Boolean,primary:Boolean,size:Int) {
            if(on&&!primary) {
                box(x,y,w,h,16,mint)
                box(x+2,y+2,w-4,h-4,14,Color(0x1c3d38))
            } else box(x,y,w,h,15,if(primary) mint else Color(0x222d38))
            text(label,0f,y+h/2f+size*0.35f,size,
                if(primary) Color(0x0b1c1a) else if(on) Color(0xa2f9e8) else ink,on||primary,x+w/2f)
        }

        text("01  物理镜片与预设",76f,148f,25,mint,true)
        text("64.0 mm",76f,204f,50,ink,true)
        text("PICO 物理镜片间距",76f,234f,21,dimText)
        calBtn("护眼柔和",76,244,376,48,false,false,23)
        calBtn("跟随系统",76,298,376,48,true,false,23)
        calBtn("影院立体",76,352,376,48,false,false,23)
        calBtn("调节 PICO 电动瞳距",76,408,376,68,false,false,26)

        g.color=Color(0x59050a10,true);g.fillOval(768-142,274-142,284,284)
        for(k in 0 until 48) {
            val at=g.transform
            g.rotate(Math.toRadians(k*7.5),768.0,274.0)
            g.color=if(k%6==0) Color(0xd9ffffff.toInt(),true) else Color(0x73ffffff,true)
            g.stroke=BasicStroke(if(k%6==0) 3f else 2f)
            g.drawLine(768,140,768,if(k%6==0) 160 else 153)
            g.transform=at
        }
        g.color=Color(0xe6ffffff.toInt(),true);g.stroke=BasicStroke(2.5f)
        g.drawOval(768-90,274-90,180,180)
        box(700,273,136,2,1,Color(0x99ffffff.toInt(),true))
        g.color=ink;g.fillOval(764,270,9,9)

        val planeX=intArrayOf(590,768,946)
        val planeNames=listOf("近 · 出屏","屏面基准","远 · 景深")
        val planeColors=listOf(mint,ink,amber)
        for(i in 0..2) {
            box(planeX[i]-18,410,36,3,2,planeColors[i])
            text(planeNames[i],0f,433f,22,planeColors[i],true,planeX[i].toFloat())
        }
        text("左眼青线  |  右眼橙线  (闭单眼查清晰度)",0f,458f,20,dimText,false,768f)

        // Preview of the XR shader's stereo Nonius half-lines and Near/Far depth rings.
        val teal=Color(0x73f5db)
        g.stroke=BasicStroke(5f,BasicStroke.CAP_ROUND,BasicStroke.CAP_ROUND)
        g.color=teal;g.drawLine(768,202,768,268)
        g.color=amber;g.drawLine(768,280,768,346)
        g.stroke=BasicStroke(2.5f)
        g.color=Color(0x3359f2d9,true);g.fillOval(590-30,274-30,60,60)
        g.color=Color(0x59f2d9);g.drawOval(590-22,274-22,44,44)
        g.fillOval(590-4,274-4,9,9)
        g.color=Color(0x33ffbb5d,true);g.fillOval(946-30,274-30,60,60)
        g.color=amber;g.drawOval(946-22,274-22,44,44)
        g.fillOval(946-4,274-4,9,9)

        text("02  虚拟眼距与会聚",1068f,148f,25,mint,true)
        text("跟随系统 (64.0 mm)",1068f,200f,35,ink,true)
        box(1074,234,356,8,4,Color(0x38ffffff,true))
        val knobX=1074+Math.round(356*(640-580)/140f)
        box(1074,234,knobX-1074,8,4,mint)
        for(t in 580..720 step 10) {
            val tx=1074+(t-580)*356/140
            box(tx-1,246,2,6,1,Color(0x44ffffff,true))
        }
        g.color=mint;g.fillOval(knobX-15,223,30,30)
        g.color=Color(0x88ffffff.toInt(),true);g.stroke=BasicStroke(2f)
        g.drawOval(knobX-21,217,42,42)
        calBtn("−0.5",1068,276,188,54,false,false,26)
        calBtn("+0.5",1270,276,188,54,false,false,26)

        text("会聚平面（防斗鸡眼）",1068f,380f,22,dimText,true)
        text("标准 0",1332f,380f,24,ink,true)
        calBtn("← 推远护眼",1068,408,188,68,false,false,23)
        calBtn("增强出屏 →",1270,408,188,68,false,false,23)

        box(76,512,1384,2,1,Color(0x24ffffff,true))
        calBtn("B / Y 取消",76,528,220,68,false,false,24)
        text("拖动滑杆或一键预设实时预览  ·  取消不保存",0f,573f,22,dimText,false,612f)
        calBtn("恢复跟随系统",928,528,224,68,true,false,23)
        calBtn("保存并生效",1172,528,286,68,true,true,27)

        g.dispose()
        return bmp
    }

    @JvmStatic fun main(args:Array<String>) {
        Cinema.configureDepths(true)
        val folder=File(args[0],"fixtures")
        folder.mkdirs()
        val f=Fixture()
        f.signed=true
        val h=DeskHost(f)
        h.photos.offline=true
        val movies=(1..5).map {
            Video("content://fixture/movie/$it",listOf("捕风追影","让子弹飞","星际穿越","沙丘 2","重庆森林")[it-1],
                "4K 电影合集",duration=5400+it*300L,cid=0L,position=if(it==1)302L else 0L,
                folderId="f1",folderName="4K 电影合集")
        }
        val docs=(1..5).map {
            Video("content://fixture/aerial/$it",listOf("航拍中国：海岸","雪山与峡谷","喀斯特峰林","梯田云海","夜色城市")[it-1],
                "航拍纪录片",duration=1800+it*120L,folderId="f2",folderName="航拍纪录片")
        }
        h.locals=movies+docs+h.locals
        h.folders=listOf(
            LocalFolder("f1","4K 电影合集",movies.size,movies.map{it.id}),
            LocalFolder("f2","航拍纪录片",docs.size,docs.map{it.id})
        )
        val posters=(1..10).associate{"poster$it" to poster(it)}+("demo" to poster(11))
        val art:(String)->BufferedImage?={ref->posters[ref] ?: posters.values.elementAt((ref.hashCode() and Int.MAX_VALUE)%posters.size)}

        fun save(name:String) {
            val bmp=h.paint(1536,art)
            ImageIO.write(bmp,"png",File(folder,"$name.png"))
            bmp.flush()
            println("PASS offline example $name (${bmp.width}x${bmp.height})")
        }
        val u=h.ui
        u.show(true)
        u.setEdgeMode(EdgeMode.GLASS)
        save("home-glass")
        u.setEdgeMode(EdgeMode.FADE)
        save("home-fade")
        u.setNightMode(true)
        save("home-night")
        u.go(Route.SETTINGS)
        save("settings-night")
        u.go(Route.SEARCH)
        save("search-night")
        u.back()
        u.go(Route.PROFILE)
        save("profile-night")
        u.back()
        u.detail(f.video(1))
        save("detail-night")
        u.back()
        u.setNightMode(false)
        save("settings")
        val calImg=calibrationPreview()
        ImageIO.write(calImg,"png",File(folder,"calibration.png"))
        calImg.flush()
        println("PASS offline example calibration (1536x640)")

        u.go(Route.POPULAR)
        u.setPopularMode(0)
        save("popular")
        u.go(Route.PARTITION)
        u.setRegion(1)
        save("partition")
        u.go(Route.LIVE)
        u.setLiveArea(0)
        save("live")

        u.go(Route.LOCAL)
        u.setLocalTab(0)
        save("library-all")
        u.setNightMode(true)
        save("library-night")
        u.detail(movies[0])
        save("detail-local-night")
        u.back()
        u.setNightMode(false)
        save("library")
        u.setLocalTab(1)
        save("library-folders")
        u.openLocalFolder("f1")
        save("library-folder-detail")
        u.openLocalFolder("")

        val film=art("content://fixture/movie/2")
        u.openTheater(movies[1],movies+docs,true)
        ImageIO.write(theaterFrame(h,film,true,true),"png",File(folder,"theater-dual.png"))
        u.setNightMode(true)
        ImageIO.write(theaterFrame(h,film,true,true),"png",File(folder,"theater-night.png"))
        u.setNightMode(false)
        println("PASS offline example theater-dual")
        u.closeTheater()
        u.openTheater(movies[1],movies+docs,true)
        u.togglePlaylist()
        ImageIO.write(theaterFrame(h,film,false,false),"png",File(folder,"theater-single.png"))
        println("PASS offline example theater-single")
        u.closeTheater()

        u.shelf.record(movies[0],302000L,5400000L,false)
        u.shelf.record(docs[1],612000L,2400000L,false)
        u.shelf.toggle(movies[2],false)
        u.shelf.toggle(docs[0],false)
        u.shelf.toggle(movies[3],true)

        u.go(Route.FOLDERS)
        save("folders")
        u.folder(u.page.folders.first())
        save("favorites")
        u.go(Route.FOLLOW)
        save("follow")
        u.go(Route.HISTORY)
        save("history")
        u.go(Route.LATER)
        save("later")
        u.go(Route.HOME)
        f.unreachable=true
        u.refresh()
        save("offline")
        u.close()
    }
}
