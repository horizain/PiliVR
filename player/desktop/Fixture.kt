package dev.pilivr.zipplayer

import org.json.JSONObject
import java.util.ArrayDeque

/** Deterministic guest and member simulations. No desktop fixture is fed into the APK. */
class Fixture:Catalogue {
    var signed=false
    var pendingProfile=0
    var offlineProfile=0
    var unreachable=false
    var failHome=false
    var logoutCalls=0
    var qrCalls=0
    var scans=0
    var lastQuery=""
    var lastCid=0L
    var pref=-1
    val queries=mutableListOf<Request>()
    fun video(n:Int) = Video("BV"+n.toString().padStart(10,'0'),"航拍海岸线  ·  第 $n 集","影像志",
        duration=1280,views=345612,cid=n*100L)
    override fun feed(r:Request): Feed {
        queries+=r
        if (unreachable || (failHome && r.route==Route.HOME)) throw Problem("当前为离线模式")
        if(r.route in Portal.accountPages && !signed) error("unexpected account query")
        if (r.route==Route.RESULTS && r.query=="空") return Feed(emptyList())
        val first=(r.page-1)*17+1
        return Feed((first until first+17).map(::video),r.page==1,"offset"+r.page)
    }
    override fun detail(id:String):Info {
        if (unreachable) throw Problem("当前为离线模式")
        val v=video(id.drop(2).toIntOrNull() ?: 17).copy(id=id)
        return Info(v,List(13){Part(v.cid+it,it+1,"第 ${it+1} 集   ·   远方的海",1250+it.toLong())},
            "从海岸出发，跟着海鸟越过礁石，走进潮汐之间的世界。".repeat(42),1200,"2026.12.19",218)
    }
    override fun stream(id:String,cid:Long,quality:Int):Tracks {
        if(unreachable) throw Problem("当前为离线模式")
        lastCid=cid
        pref=quality
        return Tracks("https://example.invalid/test-main","https://example.invalid/test-sound",32,852,480,"avc1")
    }
    override fun comments(aid:Long,page:Int)=List(7){Reply("读者 $it","这一段很有层次。",it*7L)}
    override fun suggestions(query:String):List<String> {
        lastQuery=query
        return listOf(query+" 的天空","海洋","海边")
    }
    override fun loginCode():QR {qrCalls++;return QR("https://example.invalid/demo","DEMO")}
    override fun poll(qr:QR):LoginStatus {
        if(++scans==1) return LoginStatus.SCANNED
        signed=true
        return LoginStatus.SUCCESS
    }
    override fun folders()=List(10){Group(it+1L,"收藏夹 $it",4+it)}
    override fun signOut(){signed=false;logoutCalls++}
    override fun member():Member?{
        if(!signed)return null
        if(offlineProfile>0){offlineProfile--;throw java.net.SocketTimeoutException()}
        if(pendingProfile>0){pendingProfile--;return null}
        return Member(12,"测试观众","")
    }
}
class TestHost(val fixture:Fixture=Fixture()):DeskHost(fixture) {
    private val a=AwtSurface({null},320)
    val waits=ArrayDeque<()->Unit>()
    val jobs=ArrayDeque<()->Unit>()
    var async=false
    var requestCode=false
    val events=mutableListOf<AuthEvent>()
    override fun auth(event:AuthEvent,code:Int){events.add(event)}
    override fun autoCode()=requestCode
    val pages=mutableSetOf<Route>()
    val geometry=linkedSetOf<String>()
    var layouts=0
    var hits=0
    override fun background(task:()->Unit) { if (async) jobs.add(task) else task() }
    override fun later(ms:Long,task:()->Unit) { if(ms>0) waits.add(task) else task() }
    fun tick() {
        val count=waits.size
        repeat(count){ waits.removeFirst()() }
    }
    override fun redraw() {
        if(!ui.active) return
        ui.draw(a)
        pages.add(ui.page.route)
        val all=ui.targets
        layouts++
        hits+=all.size
        check(all.size in 1..127)
        check(all.map{it.id}.distinct().size==all.size && all.map{it.key}.distinct().size==all.size)
        check(ui.rects().size==5*all.size)
        geometry.add(all.mapIndexed { i,t ->
            listOf(i+1,t.box.x,t.box.y,t.box.r,t.box.b).joinToString(" ")
        }.joinToString(" "))
        for (h in all) {
            val b=h.box
            check(b.x>=0 && b.y>=0 && b.r<=1536 && b.b<=1152 && b.w>=48 && b.h>=48) {
                "Invalid ${h.key} $b on ${ui.page.route}"
            }
            val first=all.firstOrNull {b.cx in it.box.x until it.box.r && b.cy in it.box.y until it.box.b}
            check(first==h) { "Obscured ${h.key} by ${first?.key} on ${ui.page.route}" }
        }
    }
    fun tap(key:String) {
        val id=ui.targets.firstOrNull {it.key==key || it.key.startsWith("$key:")}?.id
        checkNotNull(id) { "No '$key' on ${ui.page.route} ${ui.targets.map{it.key}}" }
        ui.click(id)
        redraw()
    }
    fun done(){ui.close();a.close()}
}
