package dev.pilivr.zipplayer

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
    val regionCalls=mutableListOf<Triple<Int,Int,Boolean>>()
    val popularCalls=mutableListOf<Pair<Int,Int>>()
    val liveCalls=mutableListOf<Triple<Int,Int,Boolean>>()
    val liveStreamCalls=mutableListOf<Pair<Long,Int>>()
    val likeCalls=mutableListOf<Pair<Long,Boolean>>()
    val likedAids=mutableSetOf<Long>()
    val cloudLaterCalls=mutableListOf<String>()
    val cloudLaterRemoves=mutableListOf<Long>()
    var failCloudLater=false
    val historyReports=mutableListOf<Triple<Long,Long,Long>>()

    private val titles=listOf(
        "【4K HDR】珠峰东坡徒步：在云海之上遇见银河",
        "黑神话：悟空 全 boss 无伤速通合集（持续更新）",
        "用 3000 行代码手搓一个 3D 渲染引擎",
        "【原神】新版本深渊 12 层满星攻略",
        "零基础也能看懂的 Transformer 原理",
        "潮汕牛肉火锅从现切到上桌的全过程",
        "星穹铁道 2.5 角色演示「飞霄」4K 无水印",
        "城市夜景延时：陆家嘴的蓝调时刻",
        "Rust 异步编程避坑指南：别再踩这些雷了",
        "当交响乐团奏响《星际穿越》配乐，全场起鸡皮疙瘩",
        "自驾 318 川藏线第七天，在理塘遇见日照金山",
        "周深演唱会现场《大鱼》神级 live 直拍",
        "拆解一台二十年前的胶片相机，机械结构太迷人了",
        "6000 元预算装机推荐，2K 分辨率畅玩 3A 大作",
        "硬核科普：为什么光也无法逃离黑洞事件视界？",
        "一镜到底看故宫初雪，红墙白雪美到失语",
        "咖啡拉花进阶：郁金香图案的五个关键手法",
        "【4K 修复】1997 演唱会经典现场《跨越 97》",
        "CS2 职业比赛名场面：1v5 残局极限翻盘",
        "客制化机械键盘调校：麻将音到底怎么出来的？",
        "塔克拉玛干沙漠公路骑行 200 公里，无人区星空纯净如洗",
        "显微镜下的一滴水，竟然藏着如此热闹的宇宙",
        "家常红烧肉正宗做法，肥而不腻入口即化",
        "独立游戏《空洞骑士：丝之歌》全流程实况 P1"
    )
    private val creators=listOf(
        "影视飓风","食贫道","老师好我叫何同学","极客湾Geekerwan","小约翰可汗","凉风Kaze",
        "老番茄","某幻君","中国BOY超级大猩猩","逍遥散人","-LKs-","科技美学",
        "极速拍档","盗月社食遇记","硬核拆解","先看评测"
    )
    private val regionNames=mapOf(
        1 to listOf("四月新番导视：这十部原创番绝对不能错过","【MAD】用一首《Unravel》剪完十年热血番","手绘 120 小时：让纸片人动起来有多难？","国创动画《雾山五行》打斗分镜逐帧解析"),
        4 to listOf("黑神话：悟空 全 boss 无伤速通合集","《双人成行》隐藏关卡全收集攻略","Switch 2 首发游戏实测：帧数与画质对比","CS2 职业比赛名场面：1v5 残局极限翻盘"),
        188 to listOf("用 3000 行代码手搓一个 3D 渲染引擎","鸿蒙 NEXT 深度体验：流畅度真的起飞了吗？","固态硬盘颗粒科普：QLC 到底能不能买？","手搓一台个人超算：RTX 5090 本地跑大模型实测"),
        3 to listOf("周深演唱会现场《大鱼》神级 live 直拍","用几百元的竖笛吹出百万级调音效果","当交响乐团奏响《星际穿越》配乐","古风编曲入门：五声音阶也能写出宿命感"),
        36 to listOf("零基础也能看懂的 Transformer 原理","硬核科普：为什么光也无法逃离黑洞？","显微镜下的一滴水，藏着热闹的宇宙","十五张图看懂全球经济周期")
    )
    private val liveTitles=listOf(
        "冲分上王者！输一把抽键盘，兄弟们快进来",
        "刚出的大作初见开荒，弹幕护体防剧透",
        "深夜歌回：想听什么直接打在公屏上",
        "3D 麦助眠聊天，今天也要早点休息哦",
        "【虚拟主播】新衣服首播回！来看看看看",
        "钓鱼佬永不空军！水库守大物第七天",
        "高数期末冲刺：概率论与数理统计答疑",
        "解说今晚焦点战，和直播间兄弟们一起看",
        "星露谷物语养老档，一起来种田钓鱼",
        "厨房直播：深夜食堂之麻辣小龙虾自由",
        "硬核装机直播间，在线帮粉丝写配置单",
        "电台读文：聊聊最近让你觉得治愈的瞬间"
    )

    private fun pick(list:List<String>,n:Int)=list[Math.floorMod(n,list.size)]

    fun video(n:Int):Video {
        val duration=(95+(Math.floorMod(n*137,3470))).toLong()
        val views=23500L+Math.floorMod(n.toLong()*7919L,6800000L)
        return Video("BV"+n.toString().padStart(10,'0'),pick(titles,n),pick(creators,n/3+1),
            duration=duration,views=views,cid=n*100L,poster="poster${Math.floorMod(n,10)+1}",aid=1000L+n)
    }

    override fun feed(r:Request): Feed {
        queries+=r
        if (unreachable || (failHome && r.route==Route.HOME)) throw Problem("当前为离线模式")
        if(r.route in Portal.accountPages && !signed) error("unexpected account query")
        if (r.route==Route.RESULTS && r.query=="空") return Feed(emptyList())
        val first=(r.page-1)*17+1
        return Feed((first until first+17).map(::video),r.page==1,"offset"+r.page)
    }

    override fun regionFeed(rid:Int,page:Int,ranking:Boolean):Feed {
        val pn=page.coerceAtLeast(1)
        regionCalls+=Triple(rid,pn,ranking)
        val rName=BiliCatalog.regions.firstOrNull{it.rid==rid}?.name ?: "分区"
        val base=rid*1000+(if(ranking)300 else 0)+(pn-1)*17
        val custom=regionNames[rid]
        val list=(0 until 17).map { i ->
            val n=base+i+1
            val v=video(n)
            val t=if(custom!=null && i<custom.size) custom[i] else pick(titles,n+rid*3+7)
            v.copy(title=t,subtitle="$rName · ${if(ranking) "分区排行" else "分区动态"}",
                views=v.views+(if(ranking) 120000L else 0L))
        }
        return Feed(list,more=!ranking && pn==1)
    }

    override fun popularFeed(mode:Int,page:Int):Feed {
        val pn=page.coerceAtLeast(1)
        popularCalls+=mode to pn
        val label=listOf("综合热门","全站排行","入站必刷").getOrElse(mode){"综合热门"}
        val base=when(mode){1->50000+(pn-1)*17;2->90000+(pn-1)*17;else->(pn-1)*17}
        val list=(0 until 17).map { i ->
            val v=video(base+i+1)
            v.copy(subtitle="$label · ${v.creator}")
        }
        return Feed(list,more=mode==0 && pn==1)
    }

    override fun liveFeed(areaId:Int,page:Int,following:Boolean):Feed {
        if (following && !signed) throw Problem("请先登录 B 站", -101)
        val pn=page.coerceAtLeast(1)
        liveCalls+=Triple(areaId,pn,following)
        val areaName=BiliCatalog.liveAreas.firstOrNull{it.id==areaId}?.name ?: "全部"
        val rooms=(0 until 12).map { i ->
            val room=10000L+i
            Video(id="live:$room",title=pick(liveTitles,i+areaId),creator="UP主·${pick(creators,i+areaId)}",
                poster="poster${i%10+1}",views=(1800L+Math.floorMod(areaId*977L+i*5311L,160000L))+(i*137L),
                subtitle=areaName,isLive=true,roomId=room)
        }
        return Feed(rooms,more=false)
    }

    override fun liveStream(roomId:Long,quality:Int):Tracks {
        liveStreamCalls+=roomId to quality
        return Tracks("https://example.invalid/live-$roomId.m3u8","",10000,1920,1080,"avc1",isLive=true)
    }

    override fun liveDanmuInfo(roomId:Long):LiveDanmuInfo =
        LiveDanmuInfo("tok","broadcastlv.chat.bilibili.com",443,12L)

    override fun toggleLike(aid:Long,like:Boolean):Boolean {
        likeCalls+=aid to like
        if (like) likedAids += aid else likedAids -= aid
        return true
    }

    override fun hasLiked(aid:Long):Boolean {
        if (unreachable) throw java.net.SocketTimeoutException()
        return aid in likedAids
    }

    override fun addCloudLater(bvid:String):Boolean {
        cloudLaterCalls+=bvid
        if (unreachable) throw java.net.SocketTimeoutException()
        return !failCloudLater
    }

    override fun removeCloudLater(aid:Long):Boolean {
        cloudLaterRemoves+=aid
        if (unreachable) throw java.net.SocketTimeoutException()
        return !failCloudLater
    }

    override fun reportHistory(aid:Long,cid:Long,progressSec:Long) {
        historyReports+=Triple(aid,cid,progressSec)
    }

    override fun detail(id:String):Info {
        if (unreachable) throw Problem("当前为离线模式")
        val n=id.drop(2).toIntOrNull() ?: 17
        val v=video(n).copy(id=id)
        return Info(v,List(13){Part(v.cid+it,it+1,"第 ${it+1} 集   ·   ${v.title.take(16)}",1250+it.toLong())},
            "从海岸出发，跟着海鸟越过礁石，走进潮汐之间的世界。${v.title}，记录一路上的光线、风声与人间烟火。".repeat(18),1200,"2026.12.19",v.aid)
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
            check(b.x>=0 && b.y>=0 && b.r<=1536 && b.b<=1344 && b.w>=48 && b.h>=48) {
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
