package com.svcrvc.app

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.OpenableColumns
import android.util.Log
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import com.svcrvc.core.RvcEngine
import com.svcrvc.core.RvcOptions
import com.svcrvc.core.WavIO
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * One-screen app: import models -> pick a dry vocal -> choose pitch -> convert on device -> play / share.
 * Models live in  <external files>/models  =  /sdcard/Android/data/com.svcrvc.app/files/models
 * (fill it with "Import model files" or `adb push`, see android/README.md).
 */
class MainActivity : AppCompatActivity() {

    private val tag = "SvcRvc"
    private lateinit var modelsInfo: TextView
    private lateinit var voiceSpinner: Spinner
    private lateinit var inputInfo: TextView
    private lateinit var pitchLabel: TextView
    private lateinit var pitchSeek: SeekBar
    private lateinit var threadsLabel: TextView
    private lateinit var threadsSeek: SeekBar
    private lateinit var xnnpack: CheckBox
    private lateinit var btnConvert: Button
    private lateinit var progress: ProgressBar
    private lateinit var logView: TextView

    private var inputUri: Uri? = null
    private var inputName: String = "input"
    private var resultFile: File? = null
    private var player: MediaPlayer? = null
    private var engine: RvcEngine? = null
    private var engineKey: String? = null
    private var busy = false

    private val modelDir: File by lazy { File(getExternalFilesDir(null), "models").apply { mkdirs() } }
    private val outDir: File by lazy { getExternalFilesDir(Environment.DIRECTORY_MUSIC)!!.apply { mkdirs() } }

    private val pickModels = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isNullOrEmpty()) return@registerForActivityResult
        busy(true)
        lifecycleScope.launch {
            val copied = withContext(Dispatchers.IO) {
                uris.map { uri ->
                    val name = displayName(uri) ?: "model.onnx"
                    contentResolver.openInputStream(uri)!!.use { inp ->
                        File(modelDir, name).outputStream().use { inp.copyTo(it, 1 shl 20) }
                    }
                    name
                }
            }
            log("Imported: ${copied.joinToString()}")
            closeEngine()
            refreshModels()
            busy(false)
        }
    }

    private val pickInput = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@registerForActivityResult
        inputUri = uri
        inputName = (displayName(uri) ?: "input").substringBeforeLast('.')
        inputInfo.text = displayName(uri) ?: uri.toString()
        if (inputName.startsWith("tenor") && pitchSeek.progress == 24) pitchSeek.progress = 36  // +12 hint for test files
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        modelsInfo = findViewById(R.id.modelsInfo)
        voiceSpinner = findViewById(R.id.voiceSpinner)
        inputInfo = findViewById(R.id.inputInfo)
        pitchLabel = findViewById(R.id.pitchLabel)
        pitchSeek = findViewById(R.id.pitchSeek)
        threadsLabel = findViewById(R.id.threadsLabel)
        threadsSeek = findViewById(R.id.threadsSeek)
        xnnpack = findViewById(R.id.xnnpackCheck)
        btnConvert = findViewById(R.id.btnConvert)
        progress = findViewById(R.id.progress)
        logView = findViewById(R.id.log)

        pitchSeek.progress = 24
        threadsSeek.progress = 8   // best on Snapdragon 8 Gen 3 (see docs/ON_DEVICE_PLAN.md)
        val update = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) = updateLabels()
            override fun onStartTrackingTouch(s: SeekBar?) {}
            override fun onStopTrackingTouch(s: SeekBar?) {}
        }
        pitchSeek.setOnSeekBarChangeListener(update)
        threadsSeek.setOnSeekBarChangeListener(update)
        updateLabels()

        findViewById<Button>(R.id.btnImportModels).setOnClickListener { pickModels.launch(arrayOf("*/*")) }
        findViewById<Button>(R.id.btnPickInput).setOnClickListener { pickInput.launch(arrayOf("audio/*")) }
        btnConvert.setOnClickListener { convert() }
        findViewById<Button>(R.id.btnPlayInput).setOnClickListener { inputUri?.let { play(it) } }
        findViewById<Button>(R.id.btnPlay).setOnClickListener { resultFile?.let { play(Uri.fromFile(it)) } }
        findViewById<Button>(R.id.btnShare).setOnClickListener { share() }

        val soc = if (Build.VERSION.SDK_INT >= 31) " / ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else ""
        log("Device: ${Build.MANUFACTURER} ${Build.MODEL}$soc, Android ${Build.VERSION.RELEASE}, " +
            "${Runtime.getRuntime().availableProcessors()} cores, max heap ${Runtime.getRuntime().maxMemory() / (1 shl 20)} MB")
        // Create our folders ourselves: folders made first by `adb shell mkdir` belong to the shell user and
        // are not readable by the app on Android 11+ (install_to_phone.ps1 therefore starts the app before pushing).
        File(getExternalFilesDir(null), "inputs").mkdirs()
        refreshModels()
        if (intent?.getBooleanExtra("bench", false) == true) runBenchmark()
    }

    /**
     * Headless benchmark, started from a PC:
     *   adb shell am start -n com.svcrvc.app/.MainActivity --ez bench true --es threads "4,8" --es xnnpack "false,true" --ei repeat 2
     * Converts every audio file in <external files>/inputs (files starting with "tenor" get +12) for each
     * threads x xnnpack combination, writes the outputs to Music/bench_<config>/ and logs "BENCH ..." lines
     * (read them with `adb logcat -s SvcRvc`). Ends with a "BENCH DONE" line.
     */
    private fun runBenchmark() {
        val voice = RvcEngine.listVoices(modelDir).firstOrNull() ?: return log("BENCH ERROR no voice model")
        val threadsList = (intent.getStringExtra("threads") ?: "0").split(",").map { it.trim().toInt() }
        val xnnList = (intent.getStringExtra("xnnpack") ?: "false").split(",").map { it.trim().toBoolean() }
        val repeat = intent.getIntExtra("repeat", 1)
        val inputs = File(getExternalFilesDir(null), "inputs").listFiles()?.filter { it.isFile }?.sortedBy { it.name }
            ?: emptyList()
        if (inputs.isEmpty()) return log("BENCH ERROR no files in ${File(getExternalFilesDir(null), "inputs")}")
        busy(true)
        lifecycleScope.launch(Dispatchers.Default) {
            try {
                for (th in threadsList) for (xn in xnnList) {
                    val cfg = "t${th}_x${if (xn) 1 else 0}"
                    closeEngine()
                    val eng = RvcEngine(modelDir, voice, RvcOptions(threads = th, useXnnpack = xn))
                    engine = eng; engineKey = "$voice|$th|$xn"
                    post("BENCH cfg=$cfg load=%.2fs".format(eng.loadSeconds))
                    val dir = File(outDir, "bench_$cfg").apply { mkdirs() }
                    var audioSec = 0.0; var procSec = 0.0
                    for (rep in 1..repeat) for (f in inputs) {
                        val audio = f.inputStream().use { com.svcrvc.core.WavIO.read(it) }
                        val semis = if (f.name.startsWith("tenor")) 12 else 0
                        val r = eng.convert(RvcEngine.prepareInput(audio), semis)
                        if (rep == repeat) {
                            File(dir, f.name).outputStream().use { WavIO.writePcm16(it, r.pcm16, r.sampleRate) }
                            audioSec += r.inputSeconds; procSec += r.timings.total
                        }
                        val t = r.timings
                        post("BENCH cfg=$cfg rep=$rep file=${f.name} sec=%.2f total=%.2f rtf=%.3f hubert=%.2f fcpe=%.2f gen=%.2f".format(
                            r.inputSeconds, t.total, r.rtf, t.hubert, t.fcpe, t.generator))
                    }
                    post("BENCH SUMMARY cfg=$cfg rtf=%.3f".format(procSec / audioSec))
                }
                post("BENCH DONE")
            } catch (e: Throwable) {
                Log.e(tag, "benchmark failed", e)
                post("BENCH ERROR ${e.javaClass.simpleName}: ${e.message}")
            } finally {
                runOnUiThread { busy(false) }
            }
        }
    }

    private fun updateLabels() {
        val semis = pitchSeek.progress - 24
        pitchLabel.text = "Pitch shift: ${if (semis > 0) "+" else ""}$semis semitones  (+12 male → female, -12 female → male)"
        threadsLabel.text = "CPU threads: ${if (threadsSeek.progress == 0) "auto" else threadsSeek.progress}"
    }

    private fun refreshModels() {
        val files = modelDir.listFiles()?.sortedBy { it.name } ?: emptyList()
        val voices = RvcEngine.listVoices(modelDir)
        val shared = listOf("hubert_base.onnx", "fcpe.onnx").filter { !File(modelDir, it).isFile }
        modelsInfo.text = buildString {
            append("Folder: ${modelDir.absolutePath}\n")
            if (files.isEmpty()) append("(empty)\n")
            files.forEach { append("  ${it.name}  ${"%.1f".format(it.length() / 1048576.0)} MB\n") }
            if (shared.isNotEmpty()) append("Missing: ${shared.joinToString()}\n")
            if (voices.isEmpty()) append("No voice yet: need <voice>_gen.onnx\n")
        }
        voiceSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, voices)
        btnConvert.isEnabled = voices.isNotEmpty() && shared.isEmpty() && !busy
    }

    private fun convert() {
        val uri = inputUri ?: return toast("Pick an input audio file first")
        val voice = voiceSpinner.selectedItem as? String ?: return toast("No voice model")
        val semis = pitchSeek.progress - 24
        val opts = RvcOptions(threads = threadsSeek.progress, useXnnpack = xnnpack.isChecked)
        busy(true)
        progress.progress = 0
        lifecycleScope.launch {
            try {
                val res = withContext(Dispatchers.Default) {
                    val key = "$voice|${opts.threads}|${opts.useXnnpack}"
                    if (engine == null || engineKey != key) {
                        closeEngine()
                        post("Loading models ($voice, threads=${opts.threads}, xnnpack=${opts.useXnnpack}) ...")
                        engine = RvcEngine(modelDir, voice, opts)
                        engineKey = key
                        post("  loaded in %.1fs".format(engine!!.loadSeconds))
                    }
                    val t0 = System.nanoTime()
                    val audio = AudioDecoder.decode(this@MainActivity, uri)
                    val x = RvcEngine.prepareInput(audio)
                    post("Input: %.1fs @ %d Hz, decoded+resampled in %.2fs".format(audio.seconds, audio.sampleRate, (System.nanoTime() - t0) / 1e9))
                    val r = engine!!.convert(x, semis) { done, total ->
                        runOnUiThread { progress.progress = 100 * done / total }
                    }
                    val out = File(outDir, "${inputName}_${voice}_${if (semis >= 0) "p" else "m"}${kotlin.math.abs(semis)}.wav")
                    out.outputStream().use { WavIO.writePcm16(it, r.pcm16, r.sampleRate) }
                    out to r
                }
                val (file, r) = res
                resultFile = file
                val t = r.timings
                log("Done: %.1fs of audio in %.2fs  → RTF %.2f %s\n  hubert %.2fs | fcpe %.2fs | generator %.2fs\n  saved %s".format(
                    r.inputSeconds, t.total, r.rtf, if (r.rtf < 1) "(faster than real time)" else "", t.hubert, t.fcpe, t.generator, file.absolutePath))
                Log.i(tag, "RESULT rtf=%.3f total=%.2f hubert=%.2f fcpe=%.2f gen=%.2f sec=%.2f".format(
                    r.rtf, t.total, t.hubert, t.fcpe, t.generator, r.inputSeconds))
            } catch (e: Throwable) {
                Log.e(tag, "conversion failed", e)
                log("ERROR: ${e.javaClass.simpleName}: ${e.message}")
            } finally {
                busy(false)
            }
        }
    }

    private fun play(uri: Uri) {
        player?.release()
        player = MediaPlayer().apply {
            setDataSource(this@MainActivity, uri)
            setOnPreparedListener { it.start() }
            prepareAsync()
        }
    }

    private fun share() {
        val f = resultFile ?: return toast("Nothing converted yet")
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, "Share converted vocal"))
    }

    private fun displayName(uri: Uri): String? =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    private fun busy(b: Boolean) {
        busy = b
        btnConvert.isEnabled = !b && RvcEngine.listVoices(modelDir).isNotEmpty()
        btnConvert.text = if (b) "Working…" else "3. Convert"
    }

    private fun closeEngine() {
        engine?.close(); engine = null; engineKey = null
    }

    private fun post(msg: String) = runOnUiThread { log(msg) }
    private fun log(msg: String) {
        Log.i(tag, msg)
        logView.append(msg + "\n")
    }
    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    override fun onDestroy() {
        player?.release()
        closeEngine()
        super.onDestroy()
    }
}
