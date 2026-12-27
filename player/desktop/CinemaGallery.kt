package dev.pilivr.zipplayer

import java.awt.Color
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

/** Real player geometry rendered with the same controls as Android. No user media. */
object CinemaGallery {
    @JvmStatic fun main(args:Array<String>){
        val out=File(args.first()).apply{mkdirs()}
        val lake=ImageIO.read(File("assets/dusk-lake.png"))
        val demo=ImageIO.read(File("build/demo-thumbnail.png"))
        Cinema.configureDepths(true)
        val dayTargets=mutableMapOf<Boolean,List<List<Int>>>()
        for(night in listOf(false,true))for(settings in listOf(false,true)){
            val a=AwtSurface({null},1920,1536,640)
            val state=NowPlaying("向阳而生",504000,1440000,false,false,false,"",518,2,0,2400,90,1920,1080,settings,
                interpolate=false,captions=1,playbackHz=90,nightMode=night)
            val regions=Cinema.draw(a,state).toList().chunked(5)
            a.close()
            if(night)check(regions==dayTargets[settings]){"Night mode moved playback controls"}
            else dayTargets[settings]=regions
            check(regions.map{it[0]}.distinct().size==regions.size)
            for(t in regions){
                check(t[1]>=0&&t[2]>=0&&t[3]<=1536&&t[4]<=640&&t[3]-t[1]>=48&&t[4]-t[2]>=48)
                for(r in regions)if(r!==t)check(t[1]>=r[3]||r[1]>=t[3]||t[2]>=r[4]||r[2]>=t[4]){"Overlap $t $r"}
            }
            val name=(if(settings)"controls" else "transport")+(if(night)"-night" else "")
            val hud=a.image
            ImageIO.write(hud,"png",File(out,"$name.png"))
            val view=BufferedImage(1920,1200,BufferedImage.TYPE_INT_RGB)
            val g=view.createGraphics()
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BICUBIC)
            g.drawImage(lake,0,0,1920,1200,lake.width/5,lake.height/4,lake.width*4/5,lake.height*7/8,null)
            g.color=Color(3,8,20,73)
            g.fillRect(0,0,1920,1200)
            g.drawImage(demo,232,44,1456,819,null)
            val w=if(settings)1432 else 1120
            val h=w*5/12
            g.drawImage(hud,(1920-w)/2,(if(settings)625 else 990)-h/2,w,h,null)
            g.dispose()
            ImageIO.write(view,"png",File(out,"$name-preview.png"))
            println("PASS cinema panel $name, ${regions.size} distinct non-overlapping actions")
        }
    }
}
