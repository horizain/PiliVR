package dev.pilivr.zipplayer

import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.net.InetSocketAddress
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.SecureRandom
import java.util.Base64
import java.util.zip.Inflater
import javax.net.ssl.SSLSocket
import javax.net.ssl.SSLSocketFactory
import org.json.JSONObject

class LiveDanmakuClient @JvmOverloads constructor(
    private val host: String,
    private val port: Int,
    private val token: String,
    private val roomId: Long,
    private val uid: Long = 0L,
    private val onDanmaku: (DanmakuItem) -> Unit,
    private val onStatus: (String) -> Unit = {},
    private val hosts: List<Pair<String, Int>> = listOf(host to port)
) {
    @Volatile private var running = false
    @Volatile private var socket: SSLSocket? = null
    @Volatile private var worker: Thread? = null
    private val sendLock = Any()
    private val random = SecureRandom()

    val isRunning: Boolean
        get() = running

    fun start() {
        if (running) return
        running = true
        val t = Thread({ runLoop() }, "PiliVR-LiveDm-$roomId")
        t.isDaemon = true
        worker = t
        t.start()
    }

    fun stop() {
        running = false
        try { socket?.close() } catch (_: Exception) {}
        socket = null
        worker?.interrupt()
    }

    private fun runLoop() {
        val endpoints = hosts.filter { it.first.isNotBlank() && it.second > 0 }.ifEmpty { listOf(host to port) }
        val maxRetries = maxOf(3, endpoints.size)
        var retries = 0
        var hostIndex = 0
        while (running) {
            val (targetHost, targetPort) = endpoints[hostIndex % endpoints.size]
            val startedAt = System.currentTimeMillis()
            try {
                runSession(targetHost, targetPort)
            } catch (e: Exception) {
                if (running) onStatus("直播弹幕连接断开: ${e.message ?: "error"}")
            } finally {
                try { socket?.close() } catch (_: Exception) {}
                socket = null
            }
            if (!running) break
            if (System.currentTimeMillis() - startedAt > 60_000L) retries = 0
            if (retries >= maxRetries) {
                onStatus("直播弹幕重连失败，已停止")
                break
            }
            retries++
            hostIndex = (hostIndex + 1) % endpoints.size
            onStatus("直播弹幕重连中 ($retries/$maxRetries)...")
            try {
                Thread.sleep(retries * 1500L)
            } catch (_: InterruptedException) {
                break
            }
        }
        running = false
    }

    private fun runSession(targetHost: String, targetPort: Int) {
        onStatus("正在连接直播弹幕 $targetHost:$targetPort")
        val s = (SSLSocketFactory.getDefault().createSocket() as SSLSocket).apply {
            soTimeout = 8000
        }
        socket = s
        s.connect(InetSocketAddress(targetHost, targetPort), 8000)
        s.startHandshake()
        val input = DataInputStream(s.getInputStream())
        val output = DataOutputStream(s.getOutputStream())

        val keyBytes = ByteArray(16).also { random.nextBytes(it) }
        val wsKey = Base64.getEncoder().encodeToString(keyBytes)
        val req = buildString {
            append("GET /sub HTTP/1.1\r\n")
            append("Host: $targetHost:$targetPort\r\n")
            append("Upgrade: websocket\r\n")
            append("Connection: Upgrade\r\n")
            append("Sec-WebSocket-Key: $wsKey\r\n")
            append("Sec-WebSocket-Version: 13\r\n")
            append("User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) PiliVR/1.0\r\n")
            append("\r\n")
        }
        output.write(req.toByteArray(Charsets.US_ASCII))
        output.flush()

        val headBuf = ByteArrayOutputStream()
        var matched = 0
        val endSeq = byteArrayOf('\r'.code.toByte(), '\n'.code.toByte(), '\r'.code.toByte(), '\n'.code.toByte())
        while (headBuf.size() < 16384) {
            val b = input.read()
            if (b < 0) throw EOFException("EOF during handshake")
            headBuf.write(b)
            matched = if (b.toByte() == endSeq[matched]) matched + 1 else if (b.toByte() == '\r'.code.toByte()) 1 else 0
            if (matched == 4) break
        }
        val head = headBuf.toString(Charsets.US_ASCII.name())
        val statusLine = head.substringBefore("\r\n")
        if (!statusLine.startsWith("HTTP/1.1 101") && !statusLine.startsWith("HTTP/1.0 101")) {
            throw IllegalStateException("WebSocket upgrade failed: $statusLine")
        }

        s.soTimeout = 5000
        val authJson = "{\"uid\":$uid,\"roomid\":$roomId,\"protover\":2,\"platform\":\"web\",\"type\":2,\"key\":${JSONObject.quote(token)}}"
        sendWsFrame(output, 0x2, encodePacket(7, authJson.toByteArray(Charsets.UTF_8), 1))
        onStatus("直播弹幕已连接 (房间 $roomId)")

        var lastHeartbeat = System.currentTimeMillis()
        var fragmentOp = -1
        val fragmentBuf = ByteArrayOutputStream()

        while (running) {
            val now = System.currentTimeMillis()
            if (now - lastHeartbeat >= 30_000L) {
                sendWsFrame(output, 0x2, encodePacket(2, "[object Object]".toByteArray(Charsets.UTF_8), 1))
                lastHeartbeat = now
            }
            val b0 = try {
                input.read()
            } catch (e: SocketTimeoutException) {
                continue
            }
            if (b0 < 0) throw EOFException("WebSocket stream closed")
            val b1 = input.read()
            if (b1 < 0) throw EOFException("WebSocket stream closed")
            val fin = (b0 and 0x80) != 0
            val opcode = b0 and 0x0F
            val masked = (b1 and 0x80) != 0
            var len = (b1 and 0x7F).toLong()
            if (len == 126L) len = ((input.read() and 0xFF) shl 8 or (input.read() and 0xFF)).toLong()
            else if (len == 127L) {
                var v = 0L
                repeat(8) { v = (v shl 8) or (input.read() and 0xFF).toLong() }
                len = v
            }
            if (len < 0L || len > 8 * 1024 * 1024L) throw IllegalStateException("Bad WS frame size $len")
            val maskKey = if (masked) {
                val k = ByteArray(4)
                input.readFully(k)
                k
            } else null
            val payload = ByteArray(len.toInt())
            input.readFully(payload)
            if (maskKey != null) {
                for (i in payload.indices) payload[i] = (payload[i].toInt() xor maskKey[i % 4].toInt()).toByte()
            }

            when (opcode) {
                0x8 -> {
                    try { sendWsFrame(output, 0x8, ByteArray(0)) } catch (_: Exception) {}
                    throw EOFException("Server sent WebSocket close")
                }
                0x9 -> sendWsFrame(output, 0xA, payload)
                0xA -> {}
                0x1, 0x2 -> {
                    if (fin) {
                        dispatchMessage(opcode, payload)
                    } else {
                        fragmentOp = opcode
                        fragmentBuf.reset()
                        fragmentBuf.write(payload)
                    }
                }
                0x0 -> {
                    if (fragmentOp != -1) {
                        fragmentBuf.write(payload)
                        if (fragmentBuf.size() > 8 * 1024 * 1024) throw IllegalStateException("Fragmented message too large")
                        if (fin) {
                            val full = fragmentBuf.toByteArray()
                            val op = fragmentOp
                            fragmentOp = -1
                            fragmentBuf.reset()
                            dispatchMessage(op, full)
                        }
                    }
                }
            }
        }
    }

    private fun dispatchMessage(opcode: Int, payload: ByteArray) {
        if (opcode != 0x2 && opcode != 0x1) return
        try {
            val items = decodePackets(payload)
            for (item in items) {
                try { onDanmaku(item) } catch (_: Exception) {}
            }
        } catch (_: Exception) {
        }
    }

    private fun sendWsFrame(out: DataOutputStream, opcode: Int, payload: ByteArray) {
        synchronized(sendLock) {
            val header = ByteArrayOutputStream()
            header.write(0x80 or (opcode and 0x0F))
            val len = payload.size
            when {
                len < 126 -> header.write(0x80 or len)
                len <= 0xFFFF -> {
                    header.write(0x80 or 126)
                    header.write((len ushr 8) and 0xFF)
                    header.write(len and 0xFF)
                }
                else -> {
                    header.write(0x80 or 127)
                    val bb = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putLong(len.toLong()).array()
                    header.write(bb)
                }
            }
            val mask = ByteArray(4).also { random.nextBytes(it) }
            header.write(mask)
            out.write(header.toByteArray())
            val masked = ByteArray(len)
            for (i in 0 until len) masked[i] = (payload[i].toInt() xor mask[i % 4].toInt()).toByte()
            out.write(masked)
            out.flush()
        }
    }

    companion object {
        private const val MAX_DECOMPRESSED_BYTES = 2 * 1024 * 1024

        fun encodePacket(op: Int, body: ByteArray, protoVer: Int = 1, seq: Int = 1): ByteArray {
            val buf = ByteBuffer.allocate(16 + body.size).order(ByteOrder.BIG_ENDIAN)
            buf.putInt(16 + body.size)
            buf.putShort(16)
            buf.putShort(protoVer.toShort())
            buf.putInt(op)
            buf.putInt(seq)
            buf.put(body)
            return buf.array()
        }

        fun decodePackets(raw: ByteArray, nowMs: Long = System.currentTimeMillis()): List<DanmakuItem> {
            return decodeInternal(raw, nowMs, 0)
        }

        private fun decodeInternal(raw: ByteArray, nowMs: Long, depth: Int): List<DanmakuItem> {
            val out = ArrayList<DanmakuItem>()
            if (depth > 4) return out
            var offset = 0
            while (offset + 16 <= raw.size) {
                val packetLen = readIntBE(raw, offset)
                val headerLen = ((raw[offset + 4].toInt() and 0xFF) shl 8) or (raw[offset + 5].toInt() and 0xFF)
                val protoVer = ((raw[offset + 6].toInt() and 0xFF) shl 8) or (raw[offset + 7].toInt() and 0xFF)
                val op = readIntBE(raw, offset + 8)
                if (headerLen < 16 || packetLen < headerLen || offset.toLong() + packetLen.toLong() > raw.size.toLong()) break
                val bodyStart = offset + headerLen
                val bodyEnd = offset + packetLen
                if (op == 5) {
                    when (protoVer) {
                        2 -> {
                            val inflated = inflateBounded(raw, bodyStart, bodyEnd - bodyStart)
                            if (inflated != null) out.addAll(decodeInternal(inflated, nowMs, depth + 1))
                        }
                        0, 1 -> {
                            try {
                                val json = JSONObject(String(raw, bodyStart, bodyEnd - bodyStart, Charsets.UTF_8))
                                val cmd = json.optString("cmd", "")
                                if (cmd.startsWith("DANMU_MSG")) {
                                    val info = json.optJSONArray("info")
                                    if (info != null) {
                                        val text = info.optString(1, "")
                                        if (text.isNotBlank()) {
                                            val meta = info.optJSONArray(0)
                                            val mode = meta?.optInt(1, 1) ?: 1
                                            val fontSize = meta?.optInt(2, 25) ?: 25
                                            val color = (meta?.optInt(3, 0xFFFFFF) ?: 0xFFFFFF) and 0xFFFFFF
                                            out.add(DanmakuItem(nowMs, text, mode, color, fontSize))
                                        }
                                    }
                                }
                            } catch (_: Exception) {
                            }
                        }
                    }
                }
                offset += packetLen
            }
            return out
        }

        private fun readIntBE(b: ByteArray, off: Int): Int {
            return ((b[off].toInt() and 0xFF) shl 24) or
                ((b[off + 1].toInt() and 0xFF) shl 16) or
                ((b[off + 2].toInt() and 0xFF) shl 8) or
                (b[off + 3].toInt() and 0xFF)
        }

        private fun inflateBounded(raw: ByteArray, off: Int, len: Int): ByteArray? {
            val inflater = Inflater()
            return try {
                inflater.setInput(raw, off, len)
                val out = ByteArrayOutputStream()
                val buf = ByteArray(8192)
                while (!inflater.finished()) {
                    val n = inflater.inflate(buf)
                    if (n == 0) {
                        if (inflater.needsInput() || inflater.needsDictionary()) break
                    } else {
                        out.write(buf, 0, n)
                        if (out.size() > MAX_DECOMPRESSED_BYTES) return null
                    }
                }
                if (out.size() == 0) null else out.toByteArray()
            } catch (_: Exception) {
                null
            } finally {
                inflater.end()
            }
        }
    }
}
