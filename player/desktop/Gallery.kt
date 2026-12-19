package dev.pilivr.zipplayer

import java.io.File
import javax.imageio.ImageIO

/** Network-free test contact points for layouts that require a member or hardware. */
object Gallery {
    @JvmStatic fun main(args:Array<String>) {
        val folder=File(args[0],"fixtures")
        folder.mkdirs()
        val f=Fixture()
        f.signed=true
        val h=DeskHost(f)
        h.photos.offline=true
        h.locals=listOf(Video("content://fixture/1","捕风追影","本地片库",position=302),
            Video("content://fixture/2","让子弹飞","本地片库")) + h.locals
        fun save(name:String) {
            ImageIO.write(h.paint(),"png",File(folder,"$name.png"))
            println("PASS offline example $name")
        }
        h.ui.show(true)
        h.ui.go(Route.LOCAL)
        save("library")
        h.ui.go(Route.FOLDERS)
        save("folders")
        h.ui.folder(h.ui.page.folders.first())
        save("favorites")
        h.ui.go(Route.FOLLOW)
        save("follow")
        h.ui.go(Route.CLOUD_HISTORY)
        save("history")
        h.ui.go(Route.CLOUD_LATER)
        save("later")
        h.ui.go(Route.HOME)
        f.unreachable=true
        h.ui.refresh()
        save("offline")
        h.ui.close()
    }
}
