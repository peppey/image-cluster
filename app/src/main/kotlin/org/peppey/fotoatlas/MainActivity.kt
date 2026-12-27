package org.peppey.fotoatlas

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.database.Cursor
import android.graphics.Insets
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.drawable.GradientDrawable
import android.media.ExifInterface
import android.net.Uri
import android.os.CancellationSignal
import android.os.Build
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.Gravity
import android.view.ScaleGestureDetector
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
    private data class DocumentMetadata(
        val name: String?,
        val modified: Long?,
        val size: Long?,
        val mimeType: String?,
    )

    private lateinit var catalog: LocalCatalog
    private lateinit var smbCredentials: SmbCredentialStore
    private lateinit var sourceList: LinearLayout
    private lateinit var photoGrid: GridLayout
    private lateinit var status: TextView
    private lateinit var modelStatus: TextView
    private lateinit var indexButton: Button
    private lateinit var searchInput: EditText
    private lateinit var semanticInput: EditText
    private lateinit var yearInput: EditText
    private lateinit var screenScroll: ScrollView
    private lateinit var sections: List<View>
    private lateinit var navigation: List<Button>
    private var displayedPhotos: List<PhotoRecord> = emptyList()
    private var currentSection = 0
    private val worker = Executors.newSingleThreadExecutor()
    private val stopped = AtomicBoolean(false)
    private val scanning = AtomicBoolean(false)
    private val scanStateLock = Any()
    private val thumbnailWorker = Executors.newFixedThreadPool(2)
    @Volatile private var scanCancellation: CancellationSignal? = null
    @Volatile private var modelImportCancellation: AtomicBoolean? = null
    @Volatile private var modelImportDialog: AlertDialog? = null
    @Volatile private var pendingModelPreview: ModelBundlePreview? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        catalog = LocalCatalog(this)
        smbCredentials = SmbCredentialStore(this)
        ModelBundleImporter(File(filesDir, "models")).cleanupAbandonedPreviews()
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        val screen = createScreen()
        setContentView(screen)
        searchInput.setText(savedInstanceState?.getString("filename").orEmpty())
        yearInput.setText(savedInstanceState?.getString("year").orEmpty())
        semanticInput.setText(savedInstanceState?.getString("query").orEmpty())
        selectSection(savedInstanceState?.getInt("section") ?: 0)
        screen.requestApplyInsets()
        if (!processCacheCleanupDone) {
            processCacheCleanupDone = true
            if (!cleanupAbandonedPreviews()) {
                status.text = "Temporäre Vorschaudateien konnten nicht vollständig bereinigt werden."
                status.contentDescription = status.text
            }
        }
        reconcilePersistedGrants()
        refreshSources()
        refreshPhotos()
        refreshModelStatus()
        if (savedInstanceState?.getBoolean("scanInterrupted") == true) {
            status.text = "Die Aktualisierung wurde beim Drehen oder Verlassen angehalten. Tippe auf „Bilder aktualisieren“, um sie fortzusetzen."
            status.contentDescription = status.text
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putInt("section", currentSection)
        outState.putString("filename", searchInput.text.toString())
        outState.putString("year", yearInput.text.toString())
        outState.putString("query", semanticInput.text.toString())
        outState.putBoolean("scanInterrupted", scanning.get())
        super.onSaveInstanceState(outState)
    }

    @Deprecated("Uses platform activity navigation.")
    override fun onBackPressed() {
        if (currentSection != 0) selectSection(0) else super.onBackPressed()
    }

    override fun onDestroy() {
        requestStop()
        modelImportCancellation?.set(true)
        modelImportDialog?.dismiss()
        pendingModelPreview?.close()
        worker.shutdownNow()
        thumbnailWorker.shutdownNow()
        catalog.close()
        super.onDestroy()
    }

    @Deprecated("Uses platform activity result APIs to avoid a runtime permission dependency.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK || data == null) return
        when (requestCode) {
            PICK_FOLDER -> data.data?.let {
                addSelectedSource(it, data, folder = true, providerMayBeRemote = false)
            }
            PICK_PROVIDER_TREE -> data.data?.let {
                addSelectedSource(it, data, folder = true, providerMayBeRemote = true)
            }
            PICK_PHOTOS -> {
                val hadSources = catalog.sources().isNotEmpty()
                val uris = buildList {
                    data.data?.let(::add)
                    data.clipData?.let { clip ->
                        for (index in 0 until clip.itemCount) add(clip.getItemAt(index).uri)
                    }
                }.distinct()
                uris.forEach { addSelectedSource(it, data, folder = false) }
                if (shouldIndexFirstPhotoSelection(hadSources, uris.size, catalog.sources().size, scanning.get())) {
                    indexSources()
                }
            }
            PICK_MODEL -> data.data?.let(::promptModelImport)
        }
    }

    private fun createScreen(): View {
        val rootScroll = ScrollView(this).apply { isFillViewport = true }
        screenScroll = rootScroll
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(16))
            setBackgroundColor(0xfff3f5f9.toInt())
        }
        val horizontalPadding = dp(20)
        val verticalPadding = dp(16)
        page.setOnApplyWindowInsetsListener { view, insets ->
            val bars: Insets? = if (Build.VERSION.SDK_INT >= 30) {
                insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            } else {
                null
            }
            view.setPadding(
                horizontalPadding + (bars?.left ?: insets.systemWindowInsetLeft),
                verticalPadding + (bars?.top ?: insets.systemWindowInsetTop),
                horizontalPadding + (bars?.right ?: insets.systemWindowInsetRight),
                verticalPadding + (bars?.bottom ?: insets.systemWindowInsetBottom),
            )
            insets
        }
        page.addView(TextView(this).apply {
            text = "Fotoatlas"
            textSize = 28f
            setTextColor(0xff172c36.toInt())
            contentDescription = "Fotoatlas, ausgewählte Fotos"
        })
        val navRows = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val navRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val navRow2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        navRows.addView(navRow)
        navRows.addView(navRow2)
        navigation = listOf("Bilder", "Cluster", "Suche", "Einstellungen").mapIndexed { index, label ->
            button(label) { selectSection(index) }.apply {
                setAllCaps(false)
                (if (index < 2) navRow else navRow2).addView(this, weighted())
            }
        }
        page.addView(navRows)
        status = TextView(this).apply {
            text = "Deine Fotos bleiben an ihrem Speicherort. Fotoatlas liest nur, was du auswählst."
            textSize = 14f
            setTextColor(0xff172c36.toInt())
            setPadding(0, dp(8), 0, dp(8))
            contentDescription = text
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        page.addView(status)
        indexButton = button("Bilder aktualisieren") {
            if (scanning.get()) requestStop() else indexSources()
        }
        indexButton.visibility = View.GONE
        page.addView(indexButton)
        val gallery = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val clusters = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val search = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val settings = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        sections = listOf(gallery, clusters, search, settings)
        sections.forEach(page::addView)

        gallery.addView(TextView(this).apply {
            text = "Deine Bilder"
            textSize = 22f
            setTextColor(0xff172c36.toInt())
            setPadding(0, dp(12), 0, dp(4))
        })
        gallery.addView(button("Fotos hinzufügen") {
            startActivityForResult(
                Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "image/*"
                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                    addFlags(
                        Intent.FLAG_GRANT_READ_URI_PERMISSION or
                            Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION,
                    )
                },
                PICK_PHOTOS,
            )
        })
        photoGrid = GridLayout(this).apply {
            columnCount = 3
            useDefaultMargins = true
            contentDescription = "Bilderraster"
            addOnLayoutChangeListener { _, left, _, right, _, oldLeft, _, oldRight, _ ->
                if (right - left > 0 && right - left != oldRight - oldLeft) {
                    post { if (!isDestroyed) renderPhotos(displayedPhotos) }
                }
            }
        }
        gallery.addView(photoGrid, LinearLayout.LayoutParams(-1, -2))

        clusters.addView(TextView(this).apply {
            text = "Ähnliche Bilder entdecken"
            textSize = 22f
            setTextColor(0xff172c36.toInt())
        })
        clusters.addView(TextView(this).apply {
            text = "Fotoatlas gruppiert ähnliche Bilder auf diesem Gerät. Dafür benötigst du ein geprüftes Modell und aktualisierte Bilder."
            textSize = 16f
        })
        clusters.addView(button("Cluster öffnen") { showClusters() })
        clusters.addView(button("Modell einrichten") { showModelSetup() })

        search.addView(TextView(this).apply {
            text = "Bilder suchen"
            textSize = 22f
            setTextColor(0xff172c36.toInt())
        })
        search.addView(TextView(this).apply {
            text = "Beschreibe, was du suchst. Die Suche läuft auf diesem Gerät und benötigt ein geprüftes Modell."
            textSize = 16f
        })
        semanticInput = EditText(this).apply {
            hint = "Zum Beispiel: Strand am Meer"
            setSingleLine(true)
            imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_SEARCH
            contentDescription = "Bildbeschreibung suchen"
            setOnEditorActionListener { _, actionId, _ ->
                if (actionId == android.view.inputmethod.EditorInfo.IME_ACTION_SEARCH) {
                    semanticSearch()
                    true
                } else {
                    false
                }
            }
        }
        search.addView(semanticInput)
        search.addView(button("Bilder suchen") { semanticSearch() })
        search.addView(button("Modell einrichten") { showModelSetup() })
        search.addView(TextView(this).apply {
            text = "Optional: nach Dateiname oder Änderungsjahr filtern"
            textSize = 16f
            setPadding(0, dp(16), 0, 0)
        })
        searchInput = EditText(this).apply {
            hint = "Dateiname"
            setSingleLine(true)
            contentDescription = "Nach Dateiname filtern"
        }
        search.addView(searchInput)
        yearInput = EditText(this).apply {
            hint = "Änderungsjahr, z. B. 2024"
            setSingleLine(true)
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            contentDescription = "Nach Änderungsjahr filtern; kein Aufnahmedatum"
        }
        search.addView(yearInput)
        search.addView(TextView(this).apply {
            text = "Das Änderungsjahr stammt vom Anbieter und ist nicht unbedingt das Aufnahmedatum."
            textSize = 14f
        })
        search.addView(button("Filter auf Bilder anwenden") {
            refreshPhotos()
            selectSection(0)
        })

        settings.addView(TextView(this).apply {
            text = "Quellen und Einstellungen"
            textSize = 22f
            setTextColor(0xff172c36.toInt())
        })
        settings.addView(TextView(this).apply {
            text = "Ordner und Netzwerkquellen werden nur gelesen. Originale bleiben unverändert."
            textSize = 16f
        })
        settings.addView(button("Ordner hinzufügen") {
                startActivityForResult(
                    Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(
                        Intent.FLAG_GRANT_READ_URI_PERMISSION or
                            Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION,
                    ),
                    PICK_FOLDER,
                )
            })
        settings.addView(button("Netzwerk-Anbieter hinzufügen") {
                AlertDialog.Builder(this@MainActivity)
                    .setTitle("Android-Dokumentanbieter")
                    .setMessage("Wählen Sie einen zuvor eingerichteten Netzwerk-/NAS-Anbieter. Android oder der Anbieter verwaltet Verbindung und Anmeldung; Fotoatlas erhält nur den ausgewählten Lesezugriff. Offline-Verfügbarkeit wird nicht garantiert.")
                    .setPositiveButton("Anbieter auswählen") { _, _ ->
                        startActivityForResult(
                            Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(
                                Intent.FLAG_GRANT_READ_URI_PERMISSION or
                                    Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION,
                            ),
                            PICK_PROVIDER_TREE,
                        )
                    }
                    .setNegativeButton("Abbrechen", null)
                    .show()
            })
        settings.addView(button("NAS-Freigabe hinzufügen") {
                promptSmbSource()
            })
        settings.addView(TextView(this).apply {
            text = "Meine Quellen"
            textSize = 18f
            setPadding(0, dp(12), 0, dp(4))
        })
        sourceList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        settings.addView(sourceList)
        modelStatus = TextView(this).apply {
            text = "Kein Modell aktiviert"
            textSize = 14f
            contentDescription = text
        }
        settings.addView(modelStatus)
        settings.addView(button("Modell einrichten") { showModelSetup() })
        rootScroll.addView(page)
        return rootScroll
    }

    private fun selectSection(section: Int) {
        currentSection = section.coerceIn(0, sections.lastIndex)
        sections.forEachIndexed { index, view -> view.visibility = if (index == currentSection) View.VISIBLE else View.GONE }
        screenScroll.post { screenScroll.scrollTo(0, 0) }
        navigation.forEachIndexed { index, button ->
            button.isSelected = index == currentSection
            button.setTextColor(if (button.isSelected) Color.WHITE else 0xff172c36.toInt())
            button.background = roundedBackground(if (button.isSelected) 0xff285ba8.toInt() else 0xffe3e8f1.toInt())
            button.contentDescription = if (index == currentSection) "${button.text}, ausgewählt" else button.text
        }
    }

    private fun showModelSetup() {
        AlertDialog.Builder(this)
            .setTitle("Modell für Suche und Cluster")
            .setMessage("${modelStatus.text}\n\nFür diese Funktionen brauchst du ein vertrauenswürdiges Modellpaket auf deinem Gerät. Fotoatlas lädt nichts automatisch herunter. Beim Import prüfst du die Paketdetails und den unabhängig erhaltenen SHA-256-Wert. Aktualisiere danach deine Bilder.")
            .setNegativeButton("Später", null)
            .setPositiveButton("Paket auswählen") { _, _ ->
                startActivityForResult(
                    Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "application/zip"
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    },
                    PICK_MODEL,
                )
            }
            .show()
    }

    private fun reconcilePersistedGrants() {
        val registered = runCatching { catalog.sources().map { it.uri }.toSet() }.getOrNull() ?: return
        contentResolver.persistedUriPermissions
            .filter { it.isReadPermission && it.uri.toString() !in registered }
            .forEach { permission ->
                runCatching {
                    contentResolver.releasePersistableUriPermission(
                        permission.uri,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION,
                    )
                }
            }
    }

    private fun requestStop() {
        synchronized(scanStateLock) {
            stopped.set(true)
            scanCancellation?.cancel()
        }
    }

    private fun promptSmbSource() {
        val host = EditText(this).apply {
            hint = "NAS-Adresse oder LAN-IP"
            contentDescription = "NAS-Adresse"
        }
        val share = EditText(this).apply {
            hint = "Freigabename"
            contentDescription = "SMB-Freigabe"
        }
        val root = EditText(this).apply {
            hint = "Optionaler Unterordner"
            contentDescription = "Optionaler SMB-Unterordner"
        }
        val domain = EditText(this).apply {
            hint = "Optionaler Domainname"
            contentDescription = "Optionaler SMB-Domainname"
        }
        val username = EditText(this).apply {
            hint = "Benutzername"
            contentDescription = "SMB-Benutzername"
        }
        val password = EditText(this).apply {
            hint = "Passwort"
            contentDescription = "SMB-Passwort"
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        val form = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            listOf(host, share, root, domain, username, password).forEach(::addView)
        }
        AlertDialog.Builder(this)
            .setTitle("SMB2/3-Freigabe hinzufügen")
            .setMessage("Nur ausgewählte Freigabe und Unterordner werden gelesen. Zugriff bleibt auf Port 445; SMB1 und unsichere Downgrades sind ausgeschlossen.")
            .setView(form)
            .setNegativeButton("Abbrechen", null)
            .setPositiveButton("Hinzufügen") { _, _ ->
                val hostText = host.text.toString()
                val shareText = share.text.toString()
                val rootText = root.text.toString()
                val domainText = domain.text.toString()
                val usernameText = username.text.toString()
                val passwordText = password.text.toString()
                password.text.clear()
                status.text = "SMB-Freigabe wird geprüft …"
                status.contentDescription = status.text
                worker.execute {
                    val result = runCatching {
                        require(passwordText.isNotEmpty()) { "Ein Passwort ist erforderlich" }
                        val sourceUri = SmbSource.buildUri(
                            hostText,
                            shareText,
                            rootText,
                            domainText,
                            usernameText,
                        )
                        val credentials = SmbCredentials(passwordText.toCharArray())
                        try {
                            SmbSource.parse(sourceUri).listRecursively(credentials) { stopped.get() }
                        } finally {
                            credentials.clear()
                        }
                        smbCredentials.save(sourceUri, passwordText)
                        catalog.addSource(
                            Uri.parse(sourceUri),
                            "SMB ${hostText.trim()} / ${shareText.trim()}",
                            LocalCatalog.SOURCE_SMB,
                        )
                        sourceUri
                    }
                    runOnUiThread {
                        result.fold(
                            { sourceUri ->
                                refreshSources()
                                status.text = "SMB2/3-Freigabe hinzugefügt und getestet. Das Passwort wird verschlüsselt auf diesem Gerät gespeichert."
                                status.contentDescription = status.text
                                runCatching { smbCredentials.load(sourceUri)?.clear() }
                            },
                            { error ->
                                status.text = "SMB-Freigabe nicht hinzugefügt: ${error.message ?: "Verbindung oder Zugangsdaten ungültig"}"
                                status.contentDescription = status.text
                            },
                        )
                    }
                }
            }
            .show()
    }

    private fun addSelectedSource(
        uri: Uri,
        result: Intent,
        folder: Boolean,
        providerMayBeRemote: Boolean = false,
    ) {
        val readGrant = result.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION
        if (readGrant == 0 ||
            (result.flags and Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION) == 0
        ) {
            status.text = "Dieser Anbieter erlaubt keinen dauerhaften Lesezugriff. Wählen Sie eine andere Quelle."
            status.contentDescription = status.text
            return
        }
        val grantWasPersisted = contentResolver.persistedUriPermissions.any {
            it.uri == uri && it.isReadPermission
        }
        if (runCatching { contentResolver.takePersistableUriPermission(uri, readGrant) }.isFailure) {
            status.text = "Der dauerhafte Lesezugriff konnte nicht gesichert werden. Quelle wurde nicht hinzugefügt."
            status.contentDescription = status.text
            return
        }
        val name = if (folder) "Ausgewählter Ordner" else "Ausgewähltes Foto"
        val sourceType = if (providerMayBeRemote) {
            LocalCatalog.SOURCE_DOCUMENT_PROVIDER
        } else {
            LocalCatalog.SOURCE_DEVICE
        }
        if (runCatching { catalog.addSource(uri, name, sourceType) }.isFailure) {
            if (!grantWasPersisted) {
                runCatching {
                    contentResolver.releasePersistableUriPermission(
                        uri,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION,
                    )
                }
            }
            status.text = "Die Quelle konnte nicht gespeichert werden. Quelle wurde nicht hinzugefügt."
            status.contentDescription = status.text
            return
        }
        refreshSources()
        status.text = if (providerMayBeRemote) {
            "Android-Dokumentanbieter hinzugefügt. Er kann Netzwerkzugriff benötigen; Fotoatlas garantiert keinen Offlinezugriff."
        } else {
            "Auswahl hinzugefügt. Tippe auf „Bilder aktualisieren“, um die Bilder einzulesen."
        }

        status.contentDescription = status.text
    }

    private fun refreshSources() {
        sourceList.removeAllViews()
        val sources = catalog.sources()
        indexButton.visibility = if (sources.isEmpty() && !scanning.get()) View.GONE else View.VISIBLE
        sources.forEach { source ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            row.addView(TextView(this).apply {
                text = when (source.type) {
                    LocalCatalog.SOURCE_DOCUMENT_PROVIDER ->
                        "${source.name} · Anbieter gewählt (Netzwerk nicht verifiziert) · ${source.photoCount} Bilder"
                    LocalCatalog.SOURCE_SMB ->
                        "${source.name} · SMB2/3, nur lesen · ${source.photoCount} Bilder"
                    else -> "${source.name} · SAF-Auswahl (Speicherort nicht verifiziert) · ${source.photoCount} Bilder"
                }
                textSize = 14f
                contentDescription = text
            }, LinearLayout.LayoutParams(0, -2, 1f))
            row.addView(button("Entfernen") { removeSource(source) })
            sourceList.addView(row)
        }
    }

    private fun removeSource(source: SourceRecord) {
        AlertDialog.Builder(this)
            .setTitle("Quelle entfernen?")
            .setMessage("Die lokal indizierten Einträge werden entfernt. Originale in der ausgewählten Quelle bleiben unverändert.")
            .setNegativeButton("Abbrechen", null)
            .setPositiveButton("Quelle entfernen") { _, _ -> removeSourceNow(source) }
            .show()
    }

    private fun removeSourceNow(source: SourceRecord) {
        val uri = Uri.parse(source.uri)
        catalog.removeSource(uri)
        if (source.type == LocalCatalog.SOURCE_SMB) {
            smbCredentials.remove(source.uri)
        }
        val releaseFailed = runCatching {
            contentResolver.releasePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }.isFailure
        refreshSources()
        refreshPhotos()
        refreshModelStatus()
        if (releaseFailed) {
            status.text = "Quelle entfernt; Android konnte den Zugriff noch nicht freigeben. Die App versucht es beim nächsten Start erneut."
            status.contentDescription = status.text
        }
    }

    private fun promptModelImport(uri: Uri) {
        val cancelled = AtomicBoolean(false)
        modelImportCancellation = cancelled
        val progressContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(16), dp(24), dp(8))
            addView(ProgressBar(this@MainActivity).apply { isIndeterminate = true })
            addView(TextView(this@MainActivity).apply {
                text = "Paketgröße, ZIP-SHA-256 und Manifest werden lokal geprüft. Der Dokumentanbieter kann Netzwerkzugriff nutzen."
                setPadding(0, dp(12), 0, 0)
            })
        }
        val progress = AlertDialog.Builder(this)
            .setTitle("Modellpaket prüfen")
            .setView(progressContent)
            .setNegativeButton("Abbrechen", null)
            .create()
        progress.setCancelable(false)
        progress.setOnShowListener {
            progress.getButton(AlertDialog.BUTTON_NEGATIVE).setOnClickListener {
                cancelled.set(true)
                progress.getButton(AlertDialog.BUTTON_NEGATIVE).isEnabled = false
                status.text = "Modellpaket-Prüfung wird abgebrochen …"
                status.contentDescription = status.text
            }
        }
        modelImportDialog = progress
        progress.show()
        status.text = "Modellpaket wird begrenzt zwischengespeichert und geprüft …"
        status.contentDescription = status.text
        worker.execute {
            val preview = runCatching {
                val directory = File(filesDir, "models")
                check(directory.exists() || directory.mkdirs())
                val modelStream = contentResolver.openInputStream(uri)
                    ?: error("Ausgewähltes Modellpaket kann nicht gelesen werden")
                ModelBundleImporter(directory).inspect(modelStream) { cancelled.get() }
            }
            runOnUiThread {
                progress.dismiss()
                modelImportDialog = null
                if (cancelled.get() || isFinishing || isDestroyed) {
                    preview.getOrNull()?.close()
                    modelImportCancellation = null
                    if (!isFinishing && !isDestroyed) {
                        status.text = "Modellpaket-Prüfung abgebrochen; kein Modell wurde geändert."
                        status.contentDescription = status.text
                    }
                    return@runOnUiThread
                }
                modelImportCancellation = null
                preview.fold(
                    ::showModelImportConfirmation,
                    { error ->
                        status.text = "Modellpaket-Prüfung fehlgeschlagen: ${error.message ?: "Paket ungültig"}"
                        status.contentDescription = status.text
                    },
                )
            }
        }
    }

    private fun showModelImportConfirmation(preview: ModelBundlePreview) {
        pendingModelPreview = preview
        val manifest = preview.manifest
        val details = TextView(this).apply {
            text = """
                ZIP-Größe: ${preview.archiveBytes} Bytes
                Berechneter ZIP-SHA-256: ${preview.archiveSha256}

                Nicht verifizierte Angaben aus dem Paketmanifest:
                Modell: ${manifest.name}
                Version: ${manifest.version}
                Modell-ID: ${manifest.modelId}
                Checkpoint-SHA-256: ${manifest.checkpointSha256}
                Provenienz-URL: ${manifest.sourceUrl}
                Lizenzangabe: ${manifest.licenseExpression}
                Exporter: ${manifest.exporter}
                Android-Profil: fotoatlas.android-onnx.v1

                Diese Angaben beweisen weder Herkunft noch Lizenzrechte oder Sicherheit. Die App lädt keine Modelle selbst herunter. Beim Import werden beide ONNX-Graphen ausgeführt; ein passender SHA-256 allein beweist keine Sicherheit.
            """.trimIndent()
            textSize = 13f
            setTextIsSelectable(true)
            contentDescription = text
            setPadding(dp(20), dp(12), dp(20), dp(8))
        }
        val fingerprint = EditText(this).apply {
            hint = "ZIP-SHA-256 aus unabhängigem Vertrauenskanal"
            setSingleLine(true)
            contentDescription = "Unabhängig verifizierter SHA-256 des übertragenen ZIP-Modellpakets, nicht des Checkpoints"
        }
        val trust = CheckBox(this).apply {
            text = "Ich habe den ZIP-SHA-256 unabhängig verifiziert und vertraue diesem Modellpaket."
            contentDescription = text
            setPadding(dp(20), dp(8), dp(20), dp(8))
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(ScrollView(this@MainActivity).apply {
                addView(details)
                layoutParams = LinearLayout.LayoutParams(-1, dp(260))
            })
            addView(fingerprint)
            addView(trust)
        }
        val confirmation = AlertDialog.Builder(this)
            .setTitle("Modell vertrauen und ausführen?")
            .setView(content)
            .setNegativeButton("Abbrechen", null)
            .setPositiveButton("Prüfen und importieren", null)
            .create()
        confirmation.setOnDismissListener {
            if (pendingModelPreview === preview) {
                pendingModelPreview = null
                preview.close()
            }
        }
        confirmation.setOnShowListener {
            confirmation.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val expectedHash = fingerprint.text.toString().trim().lowercase()
                when {
                    !trust.isChecked -> {
                        trust.error = "Unabhängige Verifikation und Vertrauen sind erforderlich"
                    }
                    !expectedHash.matches(Regex("[0-9a-f]{64}")) -> {
                        fingerprint.error = "Geben Sie den 64-stelligen ZIP-SHA-256 ein"
                    }
                    expectedHash != preview.archiveSha256 -> {
                        fingerprint.error = "Der erwartete Hash stimmt nicht mit dem ausgewählten ZIP überein"
                    }
                    else -> {
                        pendingModelPreview = null
                        confirmation.dismiss()
                        importModelPreview(preview, expectedHash)
                    }
                }
            }
        }
        confirmation.show()
    }

    private fun importModelPreview(preview: ModelBundlePreview, expectedHash: String) {
        val cancelled = AtomicBoolean(false)
        modelImportCancellation = cancelled
        val progressContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(16), dp(24), dp(8))
            addView(ProgressBar(this@MainActivity).apply { isIndeterminate = true })
            addView(TextView(this@MainActivity).apply {
                text = "ONNX-Modelle werden validiert und ausgeführt; bei Erfolg wird das Modell aktiviert."
                setPadding(0, dp(12), 0, 0)
            })
        }
        val progress = AlertDialog.Builder(this)
            .setTitle("Modellimport")
            .setView(progressContent)
            .setNegativeButton("Abbrechen", null)
            .create()
        progress.setCancelable(false)
        progress.setOnShowListener {
            progress.getButton(AlertDialog.BUTTON_NEGATIVE).setOnClickListener {
                cancelled.set(true)
                progress.getButton(AlertDialog.BUTTON_NEGATIVE).isEnabled = false
                status.text = "Modellimport wird abgebrochen … Ein laufender nativer ONNX-Aufruf kann noch kurz fortgesetzt werden."
                status.contentDescription = status.text
            }
        }
        modelImportDialog = progress
        progress.show()
        status.text = "Modellpaket wird lokal importiert und ausgeführt …"
        status.contentDescription = status.text
        worker.execute {
            val imported = runCatching {
                val directory = File(filesDir, "models")
                ModelBundleImporter(directory).import(preview, expectedHash) { cancelled.get() }
            }
            runOnUiThread {
                progress.dismiss()
                modelImportDialog = null
                modelImportCancellation = null
                if (isFinishing || isDestroyed) return@runOnUiThread
                status.text = imported.fold(
                    { "Modell ${it.manifest.name} geprüft und aktiviert. Indexieren Sie Bilder, um fehlende Bildvektoren zu berechnen." },
                    { error -> "Modellimport fehlgeschlagen: ${error.message ?: "Paket ungültig"}" },
                )
                status.contentDescription = status.text
                if (imported.isSuccess) refreshModelStatus()
            }
        }
    }

    private fun semanticSearch() {
        val query = semanticInput.text.toString().trim()
        val filenameFilter = searchInput.text.toString()
        val (yearIsValid, yearFilter) = readYearFilter()
        if (!yearIsValid) return
        if (query.isEmpty()) {
            status.text = "Geben Sie einen Suchtext ein."
            status.contentDescription = status.text
            return
        }
        if (scanning.get()) {
            status.text = "Warten Sie, bis die Indexierung abgeschlossen ist."
            status.contentDescription = status.text
            return
        }
        status.text = "Semantische Suche läuft lokal …"
        worker.execute {
            val search = runCatching {
                val directory = File(filesDir, "models")
                val model = ModelBundleImporter(directory).loadActiveModel()
                    ?: error("Kein Modell importiert")
                OnnxClipEncoder(model).use { encoder ->
                    val queryVector = encoder.encodeText(query)
                    val visible = catalog.photos(
                        filenameFilter,
                        yearFilter,
                        MAX_SEARCH_CANDIDATES,
                    ).associateBy { it.uri }
                    val vectors = catalog.vectors(model.manifest.profileHash)
                        .filter { it.photo.uri in visible }
                    require(vectors.isNotEmpty()) { "Für diese Filter sind keine passenden Bildvektoren vorhanden. Indexieren Sie die Bilder erneut." }
                    val ranked = VectorMath.search(
                        queryVector,
                        vectors.map { PhotoVector(it.photo.uri, it.vector) },
                        visible.keys,
                        MAX_GRID_PHOTOS,
                    )
                    ranked.mapNotNull { visible[it.id] }
                }
            }
            runOnUiThread {
                search.fold(
                    { photos ->
                        renderPhotos(photos)
                        selectSection(0)
                        status.text = "Semantische Suche: ${photos.size} lokal gespeicherte Treffer."
                    },
                    { error ->
                        status.text = "Semantische Suche nicht verfügbar: ${error.message ?: "Modell oder Embeddings fehlen"}"
                    },
                )
                status.contentDescription = status.text
            }
        }
    }

    private fun showClusters() {
        val filenameFilter = searchInput.text.toString()
        val (yearIsValid, yearFilter) = readYearFilter()
        if (!yearIsValid) return
        if (scanning.get()) {
            status.text = "Warten Sie, bis die Indexierung abgeschlossen ist."
            status.contentDescription = status.text
            return
        }
        status.text = "Cluster werden lokal berechnet …"
        worker.execute {
            val result = runCatching {
                val directory = File(filesDir, "models")
                val model = ModelBundleImporter(directory).loadActiveModel()
                    ?: error("Kein Modell importiert")
                val visibleUris = catalog.photos(filenameFilter, yearFilter, MAX_CLUSTER_PHOTOS)
                    .map { it.uri }
                    .toSet()
                val vectors = catalog.vectors(model.manifest.profileHash, MAX_SEARCH_CANDIDATES)
                    .filter { it.photo.uri in visibleUris }
                val clusters = VectorMath.cluster(vectors.map { PhotoVector(it.photo.uri, it.vector) })
                val clusteredUris = clusters.flatMap { it.members.map(PhotoVector::id) }.toSet()
                val outliers = vectors.filter { it.photo.uri !in clusteredUris }.map { it.photo }
                Triple(clusters, vectors.associate { it.photo.uri to it.photo }, outliers)
            }
            runOnUiThread {
                result.fold(
                    { (clusters, photos, outliers) -> showClusterList(clusters, photos, outliers) },
                    { error ->
                        status.text = if (error.message == "Kein Modell importiert") {
                            "Kein geprüftes Modell aktiviert. Importieren Sie ein vertrauenswürdiges Modellpaket, bevor Sie Cluster öffnen."
                        } else {
                            "Cluster nicht verfügbar: ${error.message ?: "Modell oder Embeddings fehlen"}"
                        }
                        status.contentDescription = status.text
                    },
                )
            }
        }
    }

    private fun showClusterList(
        clusters: List<PhotoCluster>,
        photos: Map<String, PhotoRecord>,
        outliers: List<PhotoRecord>,
    ) {
        val list = ZoomableClusterList()
        val pendingThumbnails = mutableListOf<Pair<String, ImageView>>()
        val islands = ClusterLandscapeLayout.layout(
            clusters,
            dp(360).toFloat(),
            dp(maxOf(300, clusters.size * 112)).toFloat(),
            dp(112).toFloat(),
        )
        val orderedClusters = islands.map { clusters[it.clusterIndex] }
        orderedClusters.forEachIndexed { index, cluster ->
            val representative = photos[cluster.members.minByOrNull(PhotoVector::id)?.id]
                ?: return@forEachIndexed
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(8), dp(8), dp(8), dp(8))
                isClickable = true
                isFocusable = true
                contentDescription = "Gruppe ${index + 1}, ${cluster.members.size} Bilder. Öffnen"
            }
            val image = ImageView(this).apply {
                contentDescription = "Beispielbild von Gruppe ${index + 1}"
                scaleType = ImageView.ScaleType.CENTER_CROP
                background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.OVAL
                    setColor(0xffdce4e4.toInt())
                }
                clipToOutline = true
            }
            row.addView(image, LinearLayout.LayoutParams(dp(80), dp(80)))
            row.addView(TextView(this).apply {
                text = "Gruppe ${index + 1}\n${cluster.members.size} ähnliche Bilder"
                textSize = 16f
                setPadding(dp(12), 0, 0, 0)
            })
            row.setOnClickListener {
                showClusterPhotos(cluster.members.mapNotNull { photos[it.id] }, "Gruppe ${index + 1}")
            }
            list.addView(row)
            pendingThumbnails += representative.uri to image
        }
        val map = ClusterLandscapeView(clusters) { island ->
            val cluster = clusters[island.clusterIndex]
            showClusterPhotos(cluster.members.mapNotNull { photos[it.id] }, island.label)
        }
        val listMode = (getSystemService(ACCESSIBILITY_SERVICE) as AccessibilityManager)
            .isTouchExplorationEnabled
        map.visibility = if (listMode) View.GONE else View.VISIBLE
        list.visibility = if (listMode) View.VISIBLE else View.GONE
        val toggle = button(if (listMode) "Karte anzeigen" else "Zugängliche Liste anzeigen") {}
        toggle.setOnClickListener {
            val showList = list.visibility != View.VISIBLE
            list.visibility = if (showList) View.VISIBLE else View.GONE
            map.visibility = if (showList) View.GONE else View.VISIBLE
            toggle.text = if (showList) "Karte anzeigen" else "Zugängliche Liste anzeigen"
            if (showList) loadListThumbnails(pendingThumbnails)
        }
        toggle.contentDescription = "Zwischen Clusterkarte und zugänglicher Gruppenliste wechseln"
        if (listMode) loadListThumbnails(pendingThumbnails)
        val zoomControls = LinearLayout(this).apply {
            addView(button("Verkleinern") {
                if (list.visibility == View.VISIBLE) list.zoomBy(0.8f) else map.zoomBy(0.8f)
            }, weighted())
            addView(button("Vergrößern") {
                if (list.visibility == View.VISIBLE) list.zoomBy(1.25f) else map.zoomBy(1.25f)
            }, weighted())
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(toggle)
            addView(zoomControls)
            addView(map, LinearLayout.LayoutParams(-1, -2))
            addView(list, LinearLayout.LayoutParams(-1, -2))
            if (clusters.isEmpty()) {
                addView(TextView(this@MainActivity).apply {
                    text = if (outliers.isEmpty()) {
                        "Keine indizierten Bildvektoren passen zu den Filtern oder es wurden keine Gruppen mit mindestens zwei ähnlichen Bildern gefunden."
                    } else {
                        "Keine Gruppen mit mindestens zwei ähnlichen Bildern gefunden."
                    }
                    contentDescription = text
                    setPadding(dp(16), dp(12), dp(16), dp(12))
                })
            }
            if (outliers.isNotEmpty()) {
                addView(button("${outliers.size} ungeclusterte Bildvektoren anzeigen") {
                    showClusterPhotos(outliers, "Ungeclusterte Bildvektoren")
                })
            }
        }
        val dialogContent = ScrollView(this).apply {
            isFillViewport = true
            addView(content)
        }
        AlertDialog.Builder(this)
            .setTitle("Clusterlandschaft · heuristische Gruppen")
            .setMessage("Gruppen beruhen auf lokalen Vektoren und den aktiven Dateiname-/Jahresfiltern. Inselpositionen approximieren die Ähnlichkeit ihrer Zentren; sie sind weder exakte Distanzen noch zusätzliche Ähnlichkeitswerte. Es werden keine Personen oder Themen benannt. Höchstens $MAX_CLUSTER_PHOTOS passende Bilder.")
            .setView(dialogContent)
            .setPositiveButton("Schließen", null)
            .show()
        status.text = "${clusters.size} heuristische Bildgruppen · ${outliers.size} ungeclusterte Bildvektoren."
        status.contentDescription = status.text
    }

    private fun loadListThumbnails(thumbnails: MutableList<Pair<String, ImageView>>) {
        thumbnails.toList().forEach { (uri, image) ->
            thumbnailWorker.execute {
                decodeThumbnail(Uri.parse(uri))?.let { bitmap ->
                    image.post { image.setImageBitmap(bitmap) }
                }
            }
        }
        thumbnails.clear()
    }

    private fun showClusterPhotos(photos: List<PhotoRecord>, group: String) {
        val grid = GridLayout(this).apply {
            columnCount = 2
            contentDescription = "Bilder in Gruppe $group"
        }
        photos.forEach { photo ->
            val cell = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                isClickable = true
                isFocusable = true
                contentDescription = photo.name
                setOnClickListener { showPhoto(photo) }
            }
            val image = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                contentDescription = "Vorschaubild: ${photo.name}"
                setBackgroundColor(0xffdce4e4.toInt())
            }
            cell.addView(image, LinearLayout.LayoutParams(dp(120), dp(120)))
            cell.addView(TextView(this).apply { text = photo.name; maxLines = 2 })
            grid.addView(cell, GridLayout.LayoutParams().apply {
                width = 0
                columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f)
                setMargins(dp(4), dp(4), dp(4), dp(8))
            })
            thumbnailWorker.execute {
                decodeThumbnail(Uri.parse(photo.uri))?.let { bitmap ->
                    image.post { image.setImageBitmap(bitmap) }
                }
            }
        }
        AlertDialog.Builder(this)
            .setTitle("$group · ${photos.size} Bilder")
            .setView(ScrollView(this).apply { addView(grid) })
            .setPositiveButton("Schließen", null)
            .show()
    }

    private inner class ZoomableClusterList : LinearLayout(this@MainActivity) {
        private var zoom = 1f
        private val scaleDetector = ScaleGestureDetector(
            this@MainActivity,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    zoom = (zoom * detector.scaleFactor).coerceIn(1f, 1.75f)
                    pivotX = width / 2f
                    pivotY = height / 2f
                    scaleX = zoom
                    scaleY = zoom
                    return true
                }
            },
        )

        init {
            orientation = VERTICAL
            contentDescription = "Zoomfähige Liste heuristischer Bildgruppen"
        }

        fun zoomBy(factor: Float) {
            zoom = (zoom * factor).coerceIn(1f, 1.75f)
            pivotX = width / 2f
            pivotY = height / 2f
            scaleX = zoom
            scaleY = zoom
        }

        override fun dispatchTouchEvent(event: android.view.MotionEvent): Boolean {
            scaleDetector.onTouchEvent(event)
            return super.dispatchTouchEvent(event)
        }
    }

    private inner class ClusterLandscapeView(
        private val clusters: List<PhotoCluster>,
        private val onIslandClick: (ClusterIsland) -> Unit,
    ) : View(this@MainActivity) {
        private val layoutCache = ClusterLandscapeLayoutCache(clusters)
        private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
        private val scaleDetector = ScaleGestureDetector(
            context,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    zoom = (zoom * detector.scaleFactor).coerceIn(1f, 2.5f)
                    if (zoom == 1f) {
                        panX = 0f
                        panY = 0f
                    }
                    invalidate()
                    return true
                }
            },
        )
        private val islandPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(37, 49, 48)
            textAlign = Paint.Align.CENTER
            textSize = 14f * resources.displayMetrics.scaledDensity
            typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
        }
        private val countPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(37, 49, 48)
            textAlign = Paint.Align.CENTER
            textSize = 12f * resources.displayMetrics.scaledDensity
            typeface = android.graphics.Typeface.create("sans-serif", android.graphics.Typeface.NORMAL)
        }
        private val palette = intArrayOf(
            Color.rgb(210, 231, 223),
            Color.rgb(220, 229, 244),
            Color.rgb(245, 225, 204),
            Color.rgb(231, 220, 240),
            Color.rgb(222, 233, 205),
            Color.rgb(244, 220, 222),
            Color.rgb(207, 231, 237),
            Color.rgb(237, 231, 198),
        )
        private var zoom = 1f
        private var panX = 0f
        private var panY = 0f
        private var downX = 0f
        private var downY = 0f
        private var lastX = 0f
        private var lastY = 0f
        private var moved = false

        init {
            contentDescription = "Zweidimensionale Clusterlandschaft. Inseln antippen, um ähnliche Bilder zu öffnen. Verfügbare Gruppen sind zusätzlich als zugängliche Liste aufgeführt."
            isFocusable = false
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }

        fun zoomBy(factor: Float) {
            zoom = (zoom * factor).coerceIn(1f, 2.5f)
            if (zoom == 1f) {
                panX = 0f
                panY = 0f
            }
            invalidate()
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val desiredWidth = dp(360)
            val width = resolveSize(desiredWidth, widthMeasureSpec)
            val columns = (width / dp(112)).coerceAtLeast(1).coerceAtMost(clusters.size.coerceAtLeast(1))
            val rows = (clusters.size.coerceAtLeast(1) + columns - 1) / columns
            val desiredHeight = maxOf(dp(300), rows * dp(112))
            setMeasuredDimension(width, resolveSize(desiredHeight, heightMeasureSpec))
        }

        private fun currentIslands(): List<ClusterIsland> =
            layoutCache.layout(width.toFloat(), height.toFloat(), dp(112).toFloat())

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            canvas.drawColor(Color.rgb(248, 248, 244))
            if (clusters.isEmpty()) return
            val islands = currentIslands()
            val save = canvas.save()
            canvas.translate(width / 2f + panX, height / 2f + panY)
            canvas.scale(zoom, zoom)
            canvas.translate(-width / 2f, -height / 2f)
            islands.forEach { island ->
                val path = islandPath(island)
                islandPaint.color = palette[(island.stableKey.hashCode() and Int.MAX_VALUE) % palette.size]
                canvas.drawPath(path, islandPaint)
                val labelY = island.centerY - textPaint.textSize * 0.15f
                canvas.drawText(island.label, island.centerX, labelY, textPaint)
                canvas.drawText(
                    "${island.imageCount} Bilder",
                    island.centerX,
                    labelY + countPaint.textSize * 1.25f,
                    countPaint,
                )
            }
            canvas.restoreToCount(save)
        }

        override fun onTouchEvent(event: MotionEvent): Boolean {
            scaleDetector.onTouchEvent(event)
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = event.x
                    downY = event.y
                    lastX = event.x
                    lastY = event.y
                    moved = false
                    return true
                }
                MotionEvent.ACTION_MOVE -> {
                    val deltaX = event.x - lastX
                    val deltaY = event.y - lastY
                    parent?.requestDisallowInterceptTouchEvent(event.pointerCount > 1 || zoom > 1f)
                    if (zoom > 1f && !scaleDetector.isInProgress) {
                        panX = (panX + deltaX).coerceIn(-width * (zoom - 1f) / 2f, width * (zoom - 1f) / 2f)
                        panY = (panY + deltaY).coerceIn(-height * (zoom - 1f) / 2f, height * (zoom - 1f) / 2f)
                        invalidate()
                    }
                    if (kotlin.math.hypot(event.x - downX, event.y - downY) > touchSlop) moved = true
                    lastX = event.x
                    lastY = event.y
                    return true
                }
                MotionEvent.ACTION_UP -> {
                    if (!moved && !scaleDetector.isInProgress) {
                        val baseX = (event.x - width / 2f - panX) / zoom + width / 2f
                        val baseY = (event.y - height / 2f - panY) / zoom + height / 2f
                        val islands = currentIslands()
                        ClusterLandscapeLayout.hitTest(islands, baseX, baseY)?.let(onIslandClick)
                    }
                    performClick()
                    parent?.requestDisallowInterceptTouchEvent(false)
                    return true
                }
                MotionEvent.ACTION_CANCEL -> {
                    parent?.requestDisallowInterceptTouchEvent(false)
                    return true
                }
            }
            return true
        }

        override fun performClick(): Boolean {
            super.performClick()
            return true
        }

        private fun islandPath(island: ClusterIsland): Path {
            val points = (0 until 12).map { index ->
                val angle = (2.0 * Math.PI * index / 12.0) - Math.PI / 2.0
                val hash = island.stableKey.hashCode() * 31 + index * 0x45d9f3b
                val variation = 0.90f + ((hash ushr 24) and 0xff) / 255f * 0.10f
                island.centerX + kotlin.math.cos(angle).toFloat() * island.radius * variation to
                    island.centerY + kotlin.math.sin(angle).toFloat() * island.radius * variation
            }
            fun midpoint(left: Pair<Float, Float>, right: Pair<Float, Float>) =
                (left.first + right.first) / 2f to (left.second + right.second) / 2f
            val path = Path()
            path.moveTo(midpoint(points.last(), points.first()).first, midpoint(points.last(), points.first()).second)
            points.indices.forEach { index ->
                val current = points[index]
                val next = points[(index + 1) % points.size]
                val end = midpoint(current, next)
                path.quadTo(current.first, current.second, end.first, end.second)
            }
            path.close()
            return path
        }
    }

    private fun indexSources() {
        if (!scanning.compareAndSet(false, true)) {
            requestStop()
            return
        }
        val cancellation = CancellationSignal()
        synchronized(scanStateLock) {
            stopped.set(false)
            scanCancellation = cancellation
        }
        indexButton.text = "Aktualisierung stoppen"
        status.text = "Indexierung läuft …"
        status.contentDescription = status.text
        worker.execute {
            var indexed = 0
            var skipped = 0
            var removed = 0
            var failed = 0
            var embeddingFailed = 0
            var cancelled = false
            val modelDirectory = File(filesDir, "models")
            val activeModel = if (modelDirectory.exists()) {
                runCatching { ModelBundleImporter(modelDirectory).loadActiveModel() }
                    .getOrNull()
            } else {
                null
            }
            val encoder = activeModel?.let { runCatching { OnnxClipEncoder(it) }.getOrNull() }
            fun embedIfNeeded(uri: Uri, photo: PhotoRecord) {
                val model = activeModel ?: return
                val inference = encoder ?: run { embeddingFailed++; return }
                if (catalog.hasEmbedding(uri, model.manifest.profileHash, photo.sha256)) return
                val bitmap = decodeThumbnail(uri, model.manifest.inputSize)
                if (bitmap == null) {
                    embeddingFailed++
                    return
                }
                try {
                    catalog.saveEmbedding(
                        photo.uri,
                        model.manifest.profileHash,
                        photo.sha256,
                        inference.encodeImage(bitmap),
                    )
                } catch (_: Exception) {
                    embeddingFailed++
                } finally {
                    bitmap.recycle()
                }
            }
            try {
                for (source in catalog.sources()) {
                    if (stopped.get()) {
                        cancelled = true
                        break
                    }
                    val uri = Uri.parse(source.uri)
                    var sourceComplete = true
                    val seenPhotos = mutableSetOf<String>()
                    try {
                        if (source.type != LocalCatalog.SOURCE_SMB) {
                            queryName(uri, cancellation)?.takeIf { it.isNotBlank() }
                                ?.let { catalog.renameSource(uri, it) }
                        }
                        val smbEntries = if (source.type == LocalCatalog.SOURCE_SMB) {
                            val credentials = smbCredentials.load(source.uri)
                                ?: throw IllegalStateException("SMB credentials unavailable")
                            try {
                                SmbSource.parse(source.uri).listRecursively(credentials) { stopped.get() }
                            } finally {
                                credentials.clear()
                            }
                        } else {
                            null
                        }
                        val documents = if (source.type == LocalCatalog.SOURCE_SMB) {
                            smbEntries!!.map { entry ->
                                Uri.parse(smbPhotoUri(source.uri, entry.relativePath))
                            }
                        } else if (DocumentsContract.isTreeUri(uri)) {
                            treeDocuments(uri, cancellation)
                        } else {
                            listOf(uri)
                        }
                        for (document in documents) {
                            if (stopped.get()) {
                                cancelled = true
                                sourceComplete = false
                                break
                            }
                            try {
                                val smbEntry = if (source.type == LocalCatalog.SOURCE_SMB) {
                                    smbEntries!!.firstOrNull {
                                        smbPhotoUri(source.uri, it.relativePath) == document.toString()
                                    }
                                } else null
                                val metadata = if (smbEntry != null) {
                                    DocumentMetadata(
                                        smbEntry.name,
                                        smbEntry.modifiedMillis,
                                        smbEntry.size,
                                        mimeTypeForName(smbEntry.name),
                                    )
                                } else {
                                    queryMetadata(document, cancellation)
                                }
                                if (metadata == null) {
                                    failed++; sourceComplete = false; continue
                                }
                                val mimeType = metadata.mimeType
                                if (mimeType == null) {
                                    failed++; sourceComplete = false; continue
                                }
                                if (!mimeType.startsWith("image/")) continue
                                seenPhotos += document.toString()
                                val name = metadata.name?.takeIf { it.isNotBlank() } ?: "Bild"
                                if (catalog.unchanged(document, metadata.size, metadata.modified, name)) {
                                    skipped++
                                    catalog.photo(document)?.let { embedIfNeeded(document, it) }
                                    continue
                                }
                                val hash = if (smbEntry != null) {
                                    val credentials = smbCredentials.load(source.uri)
                                        ?: throw IllegalStateException("SMB credentials unavailable")
                                    try {
                                        val input = SmbSource.parse(source.uri)
                                            .openRead(smbEntry.relativePath, credentials)
                                            input.use {
                                                SourceIdentity.sha256(it, MAX_IMAGE_BYTES) { stopped.get() }
                                            }
                                    } finally {
                                        credentials.clear()
                                    }
                                } else {
                                    val asset = contentResolver.openAssetFileDescriptor(
                                        document,
                                        "r",
                                        cancellation,
                                    ) ?: throw IllegalStateException("Unavailable document")
                                    asset.use { descriptor ->
                                        descriptor.createInputStream().use {
                                            SourceIdentity.sha256(it, MAX_IMAGE_BYTES) { stopped.get() }
                                        }
                                    }
                                }
                                val photo = PhotoRecord(
                                    document.toString(),
                                    name,
                                    metadata.modified,
                                    metadata.size,
                                    hash,
                                )
                                catalog.addPhoto(sourceUri = uri, record = photo)
                                embedIfNeeded(document, photo)
                                indexed++
                            } catch (_: Exception) {
                                failed++
                                sourceComplete = false
                            }
                            if ((indexed + skipped + failed) % 10 == 0) {
                                val done = indexed
                                val unchanged = skipped
                                val errors = failed
                                if (!isFinishing && !isDestroyed) runOnUiThread {
                                    status.text = "Geprüft: ${done + unchanged + errors} · gespeichert: $done · unverändert: $unchanged · nicht lesbar: $errors"
                                    status.contentDescription = status.text
                                }
                            }
                        }
                        if (stopped.get()) {
                            cancelled = true
                            sourceComplete = false
                        }
                        if (SyncPolicy.shouldPruneMissingPhotos(sourceComplete, cancelled)) {
                            removed += catalog.removeMissingPhotos(
                                uri,
                                seenPhotos,
                                { stopped.get() },
                            ) { commitTransaction ->
                                synchronized(scanStateLock) {
                                    if (SyncPolicy.shouldPruneMissingPhotos(
                                            sourceComplete,
                                            cancelled || stopped.get(),
                                        )
                                    ) {
                                        commitTransaction()
                                        true
                                    } else {
                                        false
                                    }
                                }
                            }
                        }
                    } catch (_: Exception) {
                        failed++
                        sourceComplete = false
                    }
                    if (cancelled) break
                }
            } catch (_: Exception) {
                failed++
            } finally {
                runCatching { encoder?.close() }
                val wasCancelled = cancelled || stopped.get()
                synchronized(scanStateLock) {
                    scanCancellation = null
                    scanning.set(false)
                }
                if (!isFinishing && !isDestroyed) runOnUiThread {
                    status.text = when {
                        wasCancelled -> "Angehalten · indexiert: $indexed · unverändert: $skipped · entfernt: $removed · Embedding-Fehler: $embeddingFailed. Unvollständige Quellen wurden nicht bereinigt."
                        failed > 0 -> "Abgeschlossen mit Fehlern · indexiert: $indexed · unverändert: $skipped · entfernt: $removed · nicht lesbar oder unvollständig: $failed · Embedding-Fehler: $embeddingFailed. Unvollständige Quellen wurden nicht bereinigt."
                        else -> "Fertig · indexiert: $indexed · unverändert: $skipped · entfernt: $removed · Embedding-Fehler: $embeddingFailed."
                    }
                    status.contentDescription = status.text
                    indexButton.text = "Bilder aktualisieren"
                    refreshSources()
                    refreshPhotos()
                    refreshModelStatus()
                }
            }
        }
    }

    private fun treeDocuments(treeUri: Uri, cancellation: CancellationSignal): List<Uri> {
        val result = mutableListOf<Uri>()
        val visited = mutableSetOf<String>()
        val pending = ArrayDeque<Pair<String, Int>>()
        var rowsRead = 0
        pending.add(DocumentsContract.getTreeDocumentId(treeUri) to 0)
        while (pending.isNotEmpty()) {
            if (stopped.get()) throw android.os.OperationCanceledException()
            val (parentId, depth) = pending.removeFirst()
            if (depth > MAX_DEPTH) throw IllegalStateException("Folder depth limit reached")
            val children = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentId)
            val cursor = contentResolver.query(
                children,
                arrayOf(
                    DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                    DocumentsContract.Document.COLUMN_MIME_TYPE,
                ),
                null,
                null,
                null,
                cancellation,
            ) ?: throw IllegalStateException("Folder provider unavailable")
            cursor.use {
                requireCompleteProviderResult(cursor)
                val idColumn = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val mimeColumn = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                while (cursor.moveToNext()) {
                    if (stopped.get()) throw android.os.OperationCanceledException()
                    rowsRead++
                    if (rowsRead > MAX_DOCUMENTS) throw IllegalStateException("Folder scan limit reached")
                    val mime = cursor.getString(mimeColumn)
                        ?: throw IllegalStateException("Folder provider returned an invalid row")
                    val id = cursor.getString(idColumn)
                        ?: throw IllegalStateException("Folder provider returned an invalid row")
                    if (!visited.add(id)) continue
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                        if (depth + 1 > MAX_DEPTH) throw IllegalStateException("Folder depth limit reached")
                        pending.add(id to depth + 1)
                    } else {
                        result += DocumentsContract.buildDocumentUriUsingTree(treeUri, id)
                    }
                }
                requireCompleteProviderResult(cursor)
            }
        }
        return result
    }

    private fun queryName(uri: Uri, cancellation: CancellationSignal): String? =
        queryMetadata(uri, cancellation)?.name

    private fun queryMetadata(
        uri: Uri,
        cancellation: CancellationSignal? = null,
    ): DocumentMetadata? {
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_LAST_MODIFIED,
            DocumentsContract.Document.COLUMN_SIZE,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
        )
        val cursor = if (cancellation == null) {
            contentResolver.query(uri, projection, null, null, null)
        } else {
            contentResolver.query(uri, projection, null, null, null, cancellation)
        }
        return cursor?.use { cursor ->
            requireCompleteProviderResult(cursor)
            if (!cursor.moveToFirst()) return@use null
            val metadata = DocumentMetadata(
                cursor.string(DocumentsContract.Document.COLUMN_DISPLAY_NAME),
                cursor.long(DocumentsContract.Document.COLUMN_LAST_MODIFIED),
                cursor.long(DocumentsContract.Document.COLUMN_SIZE),
                cursor.string(DocumentsContract.Document.COLUMN_MIME_TYPE),
            )
            requireCompleteProviderResult(cursor)
            metadata
        }
    }

    private fun requireCompleteProviderResult(cursor: Cursor) {
        val extras = cursor.extras
        if (extras.getBoolean(DocumentsContract.EXTRA_LOADING) ||
            !extras.getString(DocumentsContract.EXTRA_ERROR).isNullOrBlank()
        ) {
            throw IllegalStateException("Document provider returned incomplete results")
        }
    }

    private fun Cursor.string(column: String): String? {
        val index = getColumnIndex(column)
        return if (index >= 0 && !isNull(index)) getString(index) else null
    }

    private fun Cursor.long(column: String): Long? {
        val index = getColumnIndex(column)
        return if (index >= 0 && !isNull(index)) getLong(index) else null
    }

    private fun refreshPhotos() {
        if (!::photoGrid.isInitialized) return
        val (yearIsValid, year) = readYearFilter()
        if (!yearIsValid) return
        val photos = catalog.photos(searchInput.text.toString(), year, MAX_GRID_PHOTOS)
        renderPhotos(photos)
    }

    private fun readYearFilter(): Pair<Boolean, Int?> {
        val value = yearInput.text.toString().trim()
        if (value.isEmpty()) return true to null
        val year = value.toIntOrNull()
        if (value.length != 4 || year == null || year !in 1..9998) {
            status.text = "Geben Sie ein gültiges vierstelliges Jahr zwischen 0001 und 9998 ein."
            status.contentDescription = status.text
            return false to null
        }
        return true to year
    }

    private fun refreshModelStatus() {
        if (!::modelStatus.isInitialized) return
        val pointer = File(filesDir, "models/active-model")
        val state = runCatching {
            val profileHash = pointer.readText(Charsets.US_ASCII)
            val root = File(pointer.parentFile, profileHash)
            val manifest = ModelManifest.parse(File(root, "manifest.json").readBytes())
            require(manifest.profileHash == profileHash)
            val (embedded, total) = catalog.embeddingProgress(profileHash)
            "Aktiv markiert: ${manifest.name} ${manifest.version} · Bildvektoren $embedded/$total"
        }.getOrElse {
            if (pointer.exists()) "Aktives Modell ist beschädigt oder nicht verfügbar."
            else "Kein ONNX-Modell aktiviert"
        }
        modelStatus.text = state
        modelStatus.contentDescription = state
    }

    private fun renderPhotos(photos: List<PhotoRecord>) {
        if (!::photoGrid.isInitialized) return
        displayedPhotos = photos
        val availableWidth = photoGrid.width
        if (availableWidth <= 0) return
        val columns = photoGridColumns(availableWidth, dp(112))
        val cellSize = minOf(dp(140), (availableWidth / columns - dp(12)).coerceAtLeast(dp(48)))
        photoGrid.removeAllViews()
        photoGrid.columnCount = columns
        photos.forEach { photo ->
            val cell = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                background = roundedBackground(Color.WHITE)
                contentDescription = photo.name
                isClickable = true
                isFocusable = true
                minimumWidth = dp(48)
                minimumHeight = dp(48)
            }
            val image = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                contentDescription = "Vorschaubild: ${photo.name}"
                setBackgroundColor(0xffdce4e4.toInt())
            }
            cell.addView(image, LinearLayout.LayoutParams(cellSize, cellSize))
            cell.addView(TextView(this).apply {
                text = photo.name
                textSize = 12f
                maxLines = 2
            }, LinearLayout.LayoutParams(cellSize, -2))
            cell.setOnClickListener { showPhoto(photo) }
            photoGrid.addView(cell, GridLayout.LayoutParams().apply {
                width = 0
                columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f)
                setMargins(dp(4), dp(4), dp(4), dp(8))
            })
            thumbnailWorker.execute {
                val bitmap = decodeThumbnail(Uri.parse(photo.uri))
                if (bitmap != null) image.post { image.setImageBitmap(bitmap) }
            }
        }
        if (photos.isEmpty()) {
            photoGrid.addView(TextView(this).apply {
                text = "Noch keine Bilder hier. Füge Fotos hinzu oder aktualisiere eine ausgewählte Quelle."
                contentDescription = text
            }, GridLayout.LayoutParams().apply {
                width = (availableWidth - dp(16)).coerceAtLeast(0)
                columnSpec = GridLayout.spec(0, columns)
            })
        }
    }

    private fun showPhoto(photo: PhotoRecord) {
        val image = ImageView(this).apply {
            contentDescription = photo.name
            adjustViewBounds = true
        }
        AlertDialog.Builder(this)
            .setTitle(photo.name)
            .setView(image)
            .setPositiveButton("Schließen", null)
            .show()
        thumbnailWorker.execute {
            decodeThumbnail(Uri.parse(photo.uri), 1600)?.let { bitmap ->
                image.post { image.setImageBitmap(bitmap) }
            }
        }
    }

    private fun smbPhotoUri(sourceUri: String, relativePath: String): String =
        "$sourceUri#${java.net.URLEncoder.encode(relativePath, Charsets.UTF_8.name())}"

    private fun sourceUriFromPhotoUri(uri: Uri): String =
        uri.toString().substringBefore('#')

    private fun photoRelativePath(uri: Uri): String =
        java.net.URLDecoder.decode(uri.fragment.orEmpty(), Charsets.UTF_8.name())

    private fun mimeTypeForName(name: String): String =
        when (name.substringAfterLast('.', "").lowercase()) {
            "jpg", "jpeg" -> "image/jpeg"
            "png" -> "image/png"
            "gif" -> "image/gif"
            "webp" -> "image/webp"
            "bmp" -> "image/bmp"
            "heic", "heif" -> "image/heif"
            else -> ""
        }

    private fun decodeThumbnail(uri: Uri, maxDimension: Int = 480): Bitmap? = runCatching {
        val snapshot = File.createTempFile("fotoatlas-view-", ".image", cacheDir)
        try {
            val input = if (uri.scheme == "smb") {
                val sourceUri = sourceUriFromPhotoUri(uri)
                val credentials = smbCredentials.load(sourceUri)
                    ?: throw IllegalStateException("SMB credentials unavailable")
                val input = SmbSource.parse(sourceUri).openRead(photoRelativePath(uri), credentials)
                credentials.clear()
                input
            } else {
                contentResolver.openInputStream(uri) ?: return null
            }
            input.use { source ->
                snapshot.outputStream().buffered().use { output ->
                    val buffer = ByteArray(32 * 1024)
                    var total = 0L
                    while (true) {
                        val count = source.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= MAX_THUMBNAIL_BYTES)
                        output.write(buffer, 0, count)
                    }
                }
            }
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(snapshot.absolutePath, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0 ||
                bounds.outWidth.toLong() * bounds.outHeight > MAX_IMAGE_PIXELS
            ) return null
            val options = BitmapFactory.Options()
            while (maxOf(bounds.outWidth, bounds.outHeight) / options.inSampleSize > maxDimension) {
                options.inSampleSize *= 2
            }
            BitmapFactory.decodeFile(snapshot.absolutePath, options)?.let { decoded ->
                val orientation = ExifInterface(snapshot.absolutePath)
                    .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
                val transform = Matrix()
                when (orientation) {
                    ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> transform.setScale(-1f, 1f)
                    ExifInterface.ORIENTATION_ROTATE_180 -> transform.setRotate(180f)
                    ExifInterface.ORIENTATION_FLIP_VERTICAL -> transform.setScale(1f, -1f)
                    ExifInterface.ORIENTATION_TRANSPOSE -> {
                        transform.setRotate(90f)
                        transform.postScale(-1f, 1f)
                    }
                    ExifInterface.ORIENTATION_ROTATE_90 -> transform.setRotate(90f)
                    ExifInterface.ORIENTATION_TRANSVERSE -> {
                        transform.setRotate(270f)
                        transform.postScale(-1f, 1f)
                    }
                    ExifInterface.ORIENTATION_ROTATE_270 -> transform.setRotate(270f)
                    else -> Unit
                }
                if (transform.isIdentity) decoded else {
                    Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, transform, true)
                        .also { if (it !== decoded) decoded.recycle() }
                }
            }
        } finally {
            if (snapshot.exists() && !snapshot.delete()) reportPreviewCleanupFailure()
        }
    }.getOrNull()

    private fun cleanupAbandonedPreviews(): Boolean {
        val snapshots = cacheDir.listFiles { file ->
            file.name.startsWith("fotoatlas-view-") && file.name.endsWith(".image")
        } ?: return false
        var allDeleted = true
        snapshots.forEach { snapshot ->
            if (snapshot.exists() && !snapshot.delete() && snapshot.exists()) allDeleted = false
        }
        return allDeleted
    }

    private fun reportPreviewCleanupFailure() {
        if (!isFinishing && !isDestroyed) runOnUiThread {
            status.text = "Eine temporäre Vorschau konnte nicht bereinigt werden. Die App versucht es beim nächsten Start erneut."
            status.contentDescription = status.text
        }
    }

    private fun button(label: String, action: () -> Unit) = Button(this).apply {
        text = label
        minHeight = dp(48)
        setOnClickListener { action() }
    }

    private fun roundedBackground(color: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(8).toFloat()
    }

    private fun weighted() = LinearLayout.LayoutParams(0, -2, 1f)

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val PICK_FOLDER = 1
        private const val PICK_PHOTOS = 2
        private const val PICK_MODEL = 3
        private const val PICK_PROVIDER_TREE = 4
        private const val MAX_IMAGE_BYTES = 256L * 1024 * 1024
        private const val MAX_THUMBNAIL_BYTES = 32L * 1024 * 1024
        private const val MAX_IMAGE_PIXELS = 80_000_000L
        private const val MAX_DOCUMENTS = 50_000
        private const val MAX_DEPTH = 64
        private const val MAX_GRID_PHOTOS = 60
        private const val MAX_SEARCH_CANDIDATES = 10_000
        private const val MAX_CLUSTER_PHOTOS = 400
        @Volatile private var processCacheCleanupDone = false
    }
}

internal fun shouldIndexFirstPhotoSelection(
    hadSources: Boolean,
    selectedCount: Int,
    savedSourceCount: Int,
    scanning: Boolean,
): Boolean = !hadSources && selectedCount > 0 && savedSourceCount > 0 && !scanning

internal fun photoGridColumns(availableWidth: Int, minimumCellWidth: Int): Int =
    (availableWidth / minimumCellWidth).coerceIn(1, 3)
