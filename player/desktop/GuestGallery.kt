package dev.pilivr.zipplayer

import java.io.File
import java.util.concurrent.Executors
import javax.imageio.ImageIO
import org.json.JSONArray
import org.json.JSONObject

/** Export exactly what the native layout draws, using only public guest requests. */
object GuestGallery {
    @JvmStatic fun main(args:Array<String>){
        val root=File(args[0],"guest")
        root.mkdirs()
        val api=Bili()
        val h=DeskHost(api)
        val bounds=JSONObject()
        val pool=Executors.newFixedThreadPool(5)
        fun shot(name:String) {
            val refs=mutableSetOf<String>()
            h.paint { refs.add(it);null }
            refs.map { s->pool.submit {h.photos.preload(s)} }.forEach { it.get() }
            val image=h.paint()
            val count=refs.count{h.photos.get(it)!=null}
            println("${h.ui.page.route} $name · ${h.ui.targets.size} hits · $count/${refs.size} covers · ${h.ui.page.error}")
            ImageIO.write(image,"png",File(root,"$name.png"))
            val hits=JSONArray()
            for(t in h.ui.targets) {
                // Retain geometry only. Do not embed URIs in this offline viewer.
                val key=if(t.key.startsWith("card:")) t.key.split(':').take(2).joinToString(":") else t.key
                hits.put(JSONArray(listOf(key,t.box.x,t.box.y,t.box.w,t.box.h)))
            }
            bounds.put(name,hits)
        }
        try {
            h.ui.show(false)
            shot("home")
            h.ui.hero(h.ui.page)?.takeUnless{it.local}?.let {
                h.ui.detail(it)
                shot("featured")
                h.ui.back()
            }
            h.ui.confirm("topics")
            shot("topics")
            h.ui.topic("海洋纪录片")
            shot("ocean")
            h.ui.hero(h.ui.page)?.takeUnless {it.local}?.let {
                h.ui.detail(it)
                shot("ocean-film")
                h.ui.back()
            }
            h.ui.topic("")
            h.ui.go(Route.POPULAR)
            shot("popular")
            h.ui.go(Route.SEARCH)
            h.ui.type("海洋纪录片")
            h.flushDelayed()
            shot("search")
            h.ui.search("海洋纪录片")
            shot("results")
            val results=h.ui.page.list.toList()
            val found=results.firstOrNull { it.id=="BV1oh411C7yF" }
                ?: results.firstOrNull { it.duration>90 && it.title.contains("海") }
                ?: results.firstOrNull()
            if(found!=null) {
                h.ui.detail(found)
                shot("detail")
                if ((h.ui.page.meta?.parts?.size ?: 0)>1) {
                    h.ui.sub(Route.PARTS)
                    shot("parts")
                    h.ui.back()
                }
                h.ui.sub(Route.INTRO)
                shot("intro")
                h.ui.back()
                h.ui.sub(Route.RELATED)
                shot("related")
                h.ui.back()
                h.ui.sub(Route.COMMENTS)
                shot("comments")
            }
            h.ui.go(Route.HOME)
            h.ui.go(Route.FOLLOW)
            shot("follow")
            h.ui.go(Route.PROFILE)
            shot("profile")
            h.ui.go(Route.ACCOUNT)
            shot("login")
            h.ui.back()
            h.ui.go(Route.SETTINGS)
            shot("settings")
            h.ui.go(Route.ABOUT)
            shot("about")
            h.ui.go(Route.LOCAL)
            shot("local")
            h.ui.detail(h.locals.last())
            shot("file")
            h.ui.go(Route.HOME)
            // Illustrate first-party on-device lists in memory. Never call an account write API.
            results.take(5).forEachIndexed { i,item ->
                if(i<3) h.ui.shelf.toggle(item,true)
                if(i>0) h.ui.shelf.toggle(item,false)
                if(i in 1..3) h.ui.shelf.record(item, (210000+i*73000).toLong(),item.duration*1000,false)
            }
            shot("resume")
            h.ui.go(Route.LATER)
            shot("later")
            h.ui.go(Route.HOME)
            h.ui.go(Route.HISTORY)
            shot("history")
            h.ui.go(Route.SAVED)
            shot("saved")
            for ((route,name) in listOf(Route.CLOUD_LATER to "queue",Route.CLOUD_HISTORY to "recent",Route.FOLDERS to "folders")) {
                h.ui.go(route)
                shot(name)
                h.ui.back()
            }
            File(root.parentFile,"bounds.js").writeText("window.bounds=$bounds")
            h.ui.close()
        } finally {pool.shutdownNow()}
    }
}
