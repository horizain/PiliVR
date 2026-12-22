package dev.pilivr.zipplayer

import dev.pilivr.zipplayer.Route.*
import org.json.JSONObject

object PortalTest {
    @JvmStatic fun main(args:Array<String>) {
        val h=TestHost()
        val u=h.ui
        val fake=h.fixture
        fun tap(key:String) = h.tap(key)
        fun route(r:Route) = check(u.page.route==r) { "Expected $r, got ${u.page.route}" }
        fun back() = u.back()
        h.locals=(1..10).map {Video("content://media/external/video/media/$it","视频 $it","本地片库")} + h.locals
        u.show()
        route(HOME)
        tap("topics");tap("topic:1");check(fake.queries.last().route==RESULTS && u.page.query=="海洋纪录片")
        tap("resetTopic");check(fake.queries.last().route==HOME && u.page.query=="")
        val stale=u.targets.first{it.key=="hero:play"}.id
        tap("tab:POPULAR")
        route(POPULAR)
        u.click(stale)
        check(h.last==null)
        val seen=mutableListOf<String>()
        while(true) {
            seen+=u.page.visible(u.page.list).map{it.id}
            if(u.targets.none{it.key=="next"}) break
            tap("next")
        }
        check(seen==(1..34).map{fake.video(it).id}) { "Missing entries in $seen" }
        tap("prev");tap("prev");tap("prev")
        check(u.page.visible(u.page.list).map{it.id}==(13..17).map{fake.video(it).id})
        tap("card:2")
        route(DETAIL)
        check(u.page.seed?.id==fake.video(15).id)
        tap("intro");route(INTRO);tap("next");tap("prev");back()
        tap("comments");route(COMMENTS);tap("next");tap("prev");back()
        tap("related");route(RELATED);tap("card:1");route(DETAIL);back();back()
        tap("parts");route(PARTS);tap("next");tap("part:10")
        route(DETAIL)
        check(u.page.part==9)
        tap("save");tap("later")
        tap("qn:64");tap("play3d")
        check(fake.lastCid==1509L && fake.pref==64 && h.stereo && h.start==0L)
        val item=checkNotNull(h.last)
        u.hide()
        u.shelf.record(item,86260,1259000,false)
        u.show()
        tap("play2d")
        check(h.start==86000L && !h.stereo && fake.lastCid==1509L)
        tap("restart");check(h.start==0L && h.stereo)
        tap("parts");tap("prev");tap("part:1");tap("play3d")
        check(fake.lastCid==1500L && h.start==0L)
        back();route(POPULAR);check(u.page.number==2)
        tap("tab:HOME")
        check(u.hero(u.page)?.part==10)
        tap("hero:play");check(h.start==86000L && fake.lastCid==1509L)
        println("PASS 34 entries across uneven feeds, back stack, detail, parts, 3D/2D/restart, resume and exact CID")
        tap("search")
        route(SEARCH)
        tap("key:h");tap("key:a");tap("key:i")
        h.tick()
        check(fake.lastQuery=="hai")
        tap("suggest:1");route(RESULTS)
        check(u.page.query=="海洋")
        tap("edit");route(SEARCH)
        tap("erase")
        tap("bv");tap("key:a");check(u.page.query=="BVA")
        tap("delete");check(u.page.query=="BV")
        u.type("https://www.bilibili.com/video/BV1GJ411x7h7/")
        tap("submit");route(DETAIL)
        check(u.page.seed?.id=="BV1GJ411x7h7")
        back()
        u.type("空")
        tap("submit");route(RESULTS);tap("empty");route(SEARCH)
        u.type("")
        tap("clearTerms");tap("cancel");check(u.shelf.terms.isNotEmpty())
        tap("clearTerms");tap("accept");check(u.shelf.terms.isEmpty())
        tap("system");check(h.action==Action.KEYBOARD)
        tap("tab:HOME")
        tap("local");route(LOCAL)
        tap("pick");check(h.action==Action.PICK)
        tap("next");tap("next");tap("localPlay:2")
        check(h.last?.id=="demo" && h.stereo)
        tap("prev");tap("card:1");tap("play2d")
        check(h.last?.id?.endsWith("/6")==true && !h.stereo)
        back();route(LOCAL)
        tap("settings");route(SETTINGS)
        val depthTrack=u.targets.first { it.key=="spaceDepth" }
        check(depthTrack.id==Portal.SPACE_DEPTH_TRACK_ID)
        check(u.drag(depthTrack.id,depthTrack.box.r,1) && h.option.spaceDepth==135)
        check(u.drag(depthTrack.id,depthTrack.box.x,2) && h.option.spaceDepth==75)
        h.redraw()
        for(n in Cinema.depths) {tap("depth:$n");check(h.option.depth==n)}
        for(n in 0..3) {tap("level:$n");check(h.option.level==n)}
        tap("display");check(h.action==Action.DISPLAY)
        tap("ipd");check(h.action==Action.IPD)
        tap("align");check(h.action==Action.CENTER)
        tap("about");route(ABOUT);tap("exit");tap("cancel")
        println("PASS search keyboard, suggestions, BV URL, empty state, 11 local entries and player settings")

        val prefs=Shelf(h.memory)
        check(prefs.preference==64 && prefs.history.single().position==86L && prefs.later.single().part==10 && prefs.saved.single().id==item.id)
        check(h.memory.map.values.none{it.contains("example.invalid")})
        tap("profile");route(PROFILE)
        tap("history");route(HISTORY);tap("card:0");tap("play3d");check(h.start==86000L);back()
        tap("clear");tap("accept")
        check(u.shelf.history.isEmpty() && h.action==Action.CLEAR_HISTORY)
        back();tap("saved");route(SAVED);tap("card:0");tap("save");back()
        check(u.page.list.isEmpty())
        tap("tab:LATER");route(LATER);tap("card:0");tap("later");back()
        check(u.page.list.isEmpty())
        tap("tab:FOLLOW");route(FOLLOW);tap("signIn");route(ACCOUNT)
        check(fake.qrCalls==0 && fake.queries.none {it.route in Portal.accountPages})
        tap("createQR");check(fake.qrCalls==1)
        tap("enlargeQR");check(u.page.dialog=="qrZoom");tap("shrinkQR");back()
        h.tick();check(fake.scans==0)
        tap("signIn");tap("createQR");tap("enlargeQR")
        h.tick();check(u.page.status==LoginStatus.SCANNED)
        h.tick();route(FOLLOW)
        check(u.member!=null && u.page.list.isNotEmpty())
        tap("tab:LATER");tap("cloud");route(CLOUD_LATER);tap("device");route(LATER)
        tap("profile");tap("history");tap("cloud");route(CLOUD_HISTORY);tap("device");route(HISTORY);back()
        tap("saved");tap("cloud");route(FOLDERS)
        tap("next");tap("folder:9");route(FAVORITES)
        tap("profile");tap("signOut");tap("cancel");check(fake.logoutCalls==0)
        tap("signOut");tap("accept");route(HOME);check(fake.logoutCalls==1 && u.member==null)
        println("PASS local persistence, independent lists, simulated QR states, member pages and logout")
        check(h.pages.size==Route.entries.size) {"Not visited: "+(Route.entries-h.pages)}
        u.key(7);check(u.page.focus=="hero:play")
        u.key(7);check(u.page.focus=="hero:later")
        u.key(5);check(u.shelf.later.isNotEmpty())
        u.key(2);check(u.page.dialog=="exit");u.key(2);check(u.page.dialog=="")
        h.option=h.option.copy(current="测试视频",audio=true);h.redraw()
        tap("return");check(h.action==Action.RESUME)
        tap("settings");tap("audio");check(h.action==Action.AUDIO)
        tap("restart");check(h.action==Action.RESTART)
        u.key(10);check(h.action==Action.RESUME)
        for(size in listOf(1920,2400,2880)) {
            val bmp=h.paint(size);check(bmp.width==size && bmp.height==size*3/4)
        }
        println("PASS ${h.pages.size} routes · ${h.layouts} state renders · ${h.hits} validated hit regions · 1920/2400/2880")
        h.done()
        java.io.File("build/targets-v050.txt").writeText((h.geometry+scrolling()).joinToString("\n"))
        cinema()
        login()
        asynchronous()
        data()
        // Last in this test JVM. HTTPS is replaced with an offline fixture.
        LoginFlowTest.run()
    }

    private fun scrolling():Set<String>{
        val h=TestHost()
        val u=h.ui
        h.locals=(1..12).map{Video("content://media/external/video/media/$it","本地 $it","测试")}+h.locals
        h.requestCode=true
        u.show()
        val header=u.targets.first{it.key=="tab:POPULAR"}.box
        val stale=u.targets.first{it.key.startsWith("card:0:")}.id
        check(u.scroll(243)&&u.page.scrollY==243)
        check(u.targets.first{it.key=="tab:POPULAR"}.box==header)
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==548-243)
        u.click(stale)
        check(u.page.route==HOME && h.last==null)
        u.scroll(258)
        check(u.targets.none{it.key=="hero:play"})
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==u.page.top)
        h.tap("card:3");check(u.page.route==DETAIL)
        val id=u.page.seed?.id
        h.tap("intro");check(u.scroll(162)&&u.page.scrollY==162)
        u.scroll(100000);check(u.page.scrollY==u.page.limit(u.page.introLines))
        u.back()
        h.tap("parts");check(u.scroll(161))
        u.scroll(5000);h.tap("part:13")
        check(u.page.part==12&&u.page.seed?.id==id)
        h.tap("comments");check(u.scroll(203)&&u.page.scrollY==203);u.back()
        u.back()
        check(u.page.route==HOME&&u.page.scrollY==501)
        u.scroll(-503);check(u.page.scrollY==0)
        h.tap("tab:POPULAR")
        val seen=mutableSetOf<String>()
        repeat(26){
            val items=u.targets.filter{it.key.startsWith("card:")}
            for(t in items){
                check(t.box.y>=u.page.top&&t.box.b<=u.page.bottom&&t.box.h>=48)
                seen.add(t.key.substringAfterLast(":"))
            }
            u.scroll(173)
        }
        check(seen==(1..34).map{h.fixture.video(it).id}.toSet())
        check(u.page.scrollY==u.page.limit(34))
        u.scroll(-10000);check(u.page.scrollY==0)
        h.tap("local");u.scroll(90)
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==207)
        u.scroll(2000);h.tap("localPlay:12")
        check(h.last?.id=="demo")
        h.tap("profile");h.tap("signIn")
        check(h.fixture.qrCalls==1&&u.page.qr!=null)
        h.tap("enlargeQR");check(!u.scroll(60))
        u.back();u.back();h.tick();check(h.fixture.scans==0)
        h.done()
        println("PASS clipped/anchored targets, stale click rejection, scroll restore, 34 items, local list, parts, comments, intro, automatic QR and cancel")
        return h.geometry
    }
    private fun cinema(){
        val a=AwtSurface({null},640)
        val state=NowPlaying("片名",2000,80000,false,false,false,"",518,2,0,2880,90,1920,1080,false)
        val file=java.io.File("build/cinema-targets-v050.txt")
        val lines=mutableListOf<String>()
        for(open in listOf(false,true)){
            val view=state.copy(expanded=open)
            val boxes=Cinema.draw(a,view).toList().chunked(5)
            check(boxes.size==if(open)16+Cinema.depths.size else 8)
            lines+=boxes.flatten().joinToString(" ")
            val ids=boxes.map{it[0]}.toSet()
            val visited=mutableSetOf(Cinema.navigate(open,0,0,2))
            repeat(12){
                for(id in visited.toList()){
                    check(Cinema.navigate(open,id,0,2)==id)
                    for(k in 6..9)visited.add(Cinema.navigate(open,id,k,2))
                }
            }
            check(visited==ids-Cinema.SEEK)
            for(d in Cinema.depths)for(s in 0..3)for(i in 0..2) for(caption in 0..2){
                val current=view.copy(depth=d,strength=s,inspection=i,captions=caption,interpolate=caption==0)
                val selected=mutableListOf<Pair<Box,Int>>()
                val spy=object:Surface2D by a{
                    override fun lens(b:Box,track:Int):Boolean{selected.add(b to track);return true}
                }
                check(Cinema.draw(spy,current).toList().chunked(5)==boxes)
                if(open){
                    check(selected.size==5&&selected.map{it.second}.distinct().size==5)
                    for((index,id)in listOf(Cinema.STRENGTH+s,d,Cinema.INSPECT+i,
                        Cinema.INTERPOLATE+(if(current.interpolate)1 else 0),Cinema.CAPTIONS+caption).withIndex()){
                        val v=boxes.single{it[0]==id}
                        val b=selected[index].first
                        check(b.x>=v[1]&&b.y>=v[2]&&b.r<=v[3]&&b.b<=v[4])
                    }
                }
            }
        }
        file.writeText(lines.joinToString("\n"))
        a.close()
        println("PASS cinema navigation including subtitle modes, exactly one lens per row")
    }

    private fun login(){
        for(test in 0..3){
            val h=TestHost()
            val u=h.ui
            h.requestCode=true
            u.show(false)
            h.tap("profile");h.tap("signIn");h.tap("enlargeQR")
            h.tick()
            check(u.page.status==LoginStatus.SCANNED)
            if(test==0)h.fixture.pendingProfile=2
            if(test==1)h.fixture.offlineProfile=2
            if(test>=2)h.fixture.pendingProfile=3
            h.tick()
            check(u.page.qr==null&&u.page.dialog.isEmpty()&&u.page.waiting)
            if(test==3)u.back()
            repeat(2){h.tick()}
            if(test==2){
                check(!u.page.waiting&&u.page.error.isNotEmpty()&&AuthEvent.VERIFY_FAILED in h.events)
                h.tap("recheck")
            }
            check(h.fixture.qrCalls==1&&u.page.route==PROFILE)
            check((u.member!=null)==(test!=3))
            check((AuthEvent.SIGNED_IN in h.events)==(test!=3))
            h.done()
        }
        println("PASS phone confirmation, delayed account, timeouts, verify again without re-scan, cancel while checking")
    }
    private fun asynchronous() {
        val h=TestHost()
        val u=h.ui
        h.async=true
        u.show(false)
        h.tap("tab:POPULAR")
        val early=h.jobs.removeFirst()
        h.jobs.removeFirst()()
        check(u.page.route==POPULAR && u.page.list.isNotEmpty())
        early()
        check(u.page.route==POPULAR)
        h.tap("card:0")
        check(u.page.waiting)
        u.back();h.jobs.removeFirst()()
        check(u.page.route==POPULAR)
        h.tap("card:1");h.jobs.removeFirst()();h.tap("play3d")
        check(u.resolving)
        h.tap("cancel")
        h.jobs.removeFirst()()
        check(h.last==null && !u.resolving)
        h.tap("search")
        u.type("a");h.tick();u.type("b");h.tick()
        h.jobs.removeLast()();h.jobs.removeFirst()()
        check(u.page.suggestions.first().startsWith("b"))
        u.go(HOME)
        h.fixture.failHome=true
        u.refresh();h.jobs.removeFirst()()
        check(u.page.source=="热门精选")
        h.fixture.unreachable=true
        u.refresh();h.jobs.removeFirst()()
        check(u.page.error.isNotBlank())
        h.tap("local");h.tap("localPlay:0")
        check(h.last?.id=="demo")
        h.tap("tab:HOME")
        h.fixture.unreachable=false
        h.tap("retry")
        h.done();h.jobs.removeFirst()()
        println("PASS stale requests, delayed suggestions, cancellation, fallback, offline files and shutdown")
    }
    private fun data() {
        val raw=JSONObject("""{"bvid":"BV1GJ411x7h7","title":"a <em>海洋</em> &amp; b","duration":"1:02:03",
            "author":"甲","pic":"//i0.hdslb.com/x.jpg","play":222}""")
        val v=checkNotNull(Bili.video(raw))
        check(v.duration==3723L && v.title=="a 海洋 & b" && v.poster.startsWith("https://"))
        check(Web.poster("https://hdslb.com.invalid/pic").isEmpty())
        check(Web.scan("https://example.invalid/").isEmpty())
        for(host in listOf("passport.bilibili.com","account.bilibili.com")){
            check(Web.scan("https://$host/scan").isNotEmpty())
            for(url in listOf("https://$host.invalid/","https://$host@other.invalid/","http://$host/",
                "https://$host:8080/","https://other.$host/")) check(Web.scan(url).isEmpty())
        }
        check(Web.media("file:///sdcard/test.mp4").isEmpty())
        check(Web.media("https://x.bilivideo.com@other.invalid/").isEmpty())
        val d=JSONObject("""{"dash":{"video":[
            {"id":80,"base_url":"https://test.bilivideo.com/high","codecs":"hev1"},
            {"id":32,"baseUrl":"https://test.bilivideo.com/av1","codecs":"av01"},
            {"id":32,"baseUrl":"https://example.invalid/unsupported","backup_url":["https://test.bilivideo.com/low","https://test.bilivideo.com/reserve"],"codecs":"avc1"}],
            "audio":[{"bandwidth":5,"base_url":"https://test.bilivideo.com/a"},
            {"bandwidth":80,"base_url":"https://test.bilivideo.com/b"}]}}""")
        val t=Bili.tracks(d,64)
        check(t.codec=="avc1" && t.video.endsWith("low") && t.audio.endsWith("/b") && t.backupVideo.endsWith("reserve"))
        check(Bili.tracks(d,80).quality==80)
        check(runCatching {Bili.tracks(JSONObject("""{"dash":{"video":[]}}"""),80)}.exceptionOrNull() is Problem)
        println("PASS guest payload parsing, quality and codec choice, scoped HTTPS sources, clean failure")
    }
}
