package org.peppey.fotoatlas

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.database.Cursor
import android.graphics.Insets
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.CancellationSignal
import android.os.Build
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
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
    private lateinit var sourceList: LinearLayout
    private lateinit var photoGrid: GridLayout
    private lateinit var status: TextView
    private lateinit var indexButton: Button
    private lateinit var searchInput: EditText
    private lateinit var yearInput: EditText
    private val worker = Executors.newSingleThreadExecutor()
    private val stopped = AtomicBoolean(false)
    private val scanning = AtomicBoolean(false)
    private val scanStateLock = Any()
    private val thumbnailWorker = Executors.newFixedThreadPool(2)
    @Volatile private var scanCancellation: CancellationSignal? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        catalog = LocalCatalog(this)
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        val screen = createScreen()
        setContentView(screen)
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
    }

    override fun onDestroy() {
        requestStop()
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
            PICK_FOLDER -> data.data?.let { addSelectedSource(it, data, folder = true) }
            PICK_PHOTOS -> {
                val uris = buildList {
                    data.data?.let(::add)
                    data.clipData?.let { clip ->
                        for (index in 0 until clip.itemCount) add(clip.getItemAt(index).uri)
                    }
                }.distinct()
                uris.forEach { addSelectedSource(it, data, folder = false) }
            }
        }
    }

    private fun createScreen(): View {
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(16), dp(20), dp(16))
            setBackgroundColor(0xfff4f6f6.toInt())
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
            contentDescription = "Fotoatlas, lokale Fotos"
        })
        page.addView(TextView(this).apply {
            text = "Index lokal · nur lesen · Originale bleiben unverändert"
            textSize = 14f
            setPadding(0, dp(4), 0, dp(12))
        })
        page.addView(LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(button("Ordner auswählen") {
                startActivityForResult(
                    Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(
                        Intent.FLAG_GRANT_READ_URI_PERMISSION or
                            Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION,
                    ),
                    PICK_FOLDER,
                )
            }, weighted())
            addView(button("Fotos auswählen") {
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
            }, weighted())
        })
        indexButton = button("Indexieren") {
            if (scanning.get()) requestStop() else indexSources()
        }
        page.addView(indexButton)
        status = TextView(this).apply {
            text = "Wählen Sie Fotos oder einen Ordner. Es wird kein Speicherzugriff für das gesamte Gerät angefordert."
            textSize = 14f
            setPadding(0, dp(8), 0, dp(8))
            contentDescription = text
        }
        page.addView(status)
        page.addView(TextView(this).apply {
            text = "Quellen"
            textSize = 20f
            setTextColor(0xff172c36.toInt())
            setPadding(0, dp(8), 0, dp(4))
        })
        sourceList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        page.addView(sourceList)

        page.addView(TextView(this).apply {
            text = "Lokale Bilder"
            textSize = 20f
            setTextColor(0xff172c36.toInt())
            setPadding(0, dp(12), 0, dp(4))
        })
        searchInput = EditText(this).apply {
            hint = "Dateiname suchen"
            setSingleLine(true)
            contentDescription = "Nach Dateiname filtern"
        }
        page.addView(searchInput)
        yearInput = EditText(this).apply {
            hint = "Änderungsjahr, z. B. 2024"
            setSingleLine(true)
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            contentDescription = "Nach Änderungsjahr filtern; kein Aufnahmedatum"
        }
        page.addView(yearInput)
        page.addView(button("Filter anwenden") { refreshPhotos() })
        page.addView(TextView(this).apply {
            text = "Das Jahr basiert auf dem Änderungsdatum des Anbieters, nicht auf dem EXIF-Aufnahmedatum."
            textSize = 12f
            setPadding(0, dp(2), 0, dp(8))
        })
        val scroll = ScrollView(this)
        photoGrid = GridLayout(this).apply {
            columnCount = 3
            useDefaultMargins = true
            contentDescription = "Bilderraster"
        }
        scroll.addView(photoGrid)
        page.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        return page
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

    private fun addSelectedSource(uri: Uri, result: Intent, folder: Boolean) {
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
        if (runCatching { catalog.addSource(uri, name) }.isFailure) {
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
        status.text = "Quelle hinzugefügt. Indexierung startet erst nach Ihrer Auswahl."
        status.contentDescription = status.text
    }

    private fun refreshSources() {
        sourceList.removeAllViews()
        catalog.sources().forEach { source ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            row.addView(TextView(this).apply {
                text = "${source.name} · ${source.photoCount} Bilder"
                textSize = 14f
                contentDescription = "Quelle ${source.name}, ${source.photoCount} Bilder"
            }, LinearLayout.LayoutParams(0, -2, 1f))
            row.addView(button("Entfernen") { removeSource(source) })
            sourceList.addView(row)
        }
    }

    private fun removeSource(source: SourceRecord) {
        val uri = Uri.parse(source.uri)
        catalog.removeSource(uri)
        val releaseFailed = runCatching {
            contentResolver.releasePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }.isFailure
        refreshSources()
        refreshPhotos()
        if (releaseFailed) {
            status.text = "Quelle entfernt; Android konnte den Zugriff noch nicht freigeben. Die App versucht es beim nächsten Start erneut."
            status.contentDescription = status.text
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
        indexButton.text = "Index stoppen"
        status.text = "Indexierung läuft …"
        status.contentDescription = status.text
        worker.execute {
            var indexed = 0
            var skipped = 0
            var removed = 0
            var failed = 0
            var cancelled = false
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
                        queryName(uri, cancellation)?.takeIf { it.isNotBlank() }
                            ?.let { catalog.renameSource(uri, it) }
                        val documents = if (DocumentsContract.isTreeUri(uri)) {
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
                                val metadata = queryMetadata(document, cancellation)
                                if (metadata == null) {
                                    failed++
                                    sourceComplete = false
                                    continue
                                }
                                val mimeType = metadata.mimeType
                                if (mimeType == null) {
                                    failed++
                                    sourceComplete = false
                                    continue
                                }
                                if (!mimeType.startsWith("image/")) continue
                                seenPhotos += document.toString()
                                val name = metadata.name?.takeIf { it.isNotBlank() } ?: "Bild"
                                if (catalog.unchanged(document, metadata.size, metadata.modified, name)) {
                                    skipped++
                                    continue
                                }
                                val asset = contentResolver.openAssetFileDescriptor(
                                    document,
                                    "r",
                                    cancellation,
                                ) ?: throw IllegalStateException("Unavailable document")
                                val hash = asset.use { descriptor ->
                                    descriptor.createInputStream().use {
                                        SourceIdentity.sha256(it, MAX_IMAGE_BYTES) { stopped.get() }
                                    }
                                }
                                catalog.addPhoto(
                                    sourceUri = uri,
                                    PhotoRecord(
                                        document.toString(),
                                        name,
                                        metadata.modified,
                                        metadata.size,
                                        hash,
                                    ),
                                )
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
                val wasCancelled = cancelled || stopped.get()
                synchronized(scanStateLock) {
                    scanCancellation = null
                    scanning.set(false)
                }
                if (!isFinishing && !isDestroyed) runOnUiThread {
                    status.text = when {
                        wasCancelled -> "Angehalten · indexiert: $indexed · unverändert: $skipped · entfernt: $removed. Unvollständige Quellen wurden nicht bereinigt."
                        failed > 0 -> "Abgeschlossen mit Fehlern · indexiert: $indexed · unverändert: $skipped · entfernt: $removed · nicht lesbar oder unvollständig: $failed. Unvollständige Quellen wurden nicht bereinigt."
                        else -> "Fertig · indexiert: $indexed · unverändert: $skipped · entfernt: $removed."
                    }
                    status.contentDescription = status.text
                    indexButton.text = "Indexieren"
                    refreshSources()
                    refreshPhotos()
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
        val year = yearInput.text.toString().takeIf { it.length == 4 }?.toIntOrNull()
        val photos = catalog.photos(searchInput.text.toString(), year, MAX_GRID_PHOTOS)
        photoGrid.removeAllViews()
        photos.forEach { photo ->
            val cell = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                contentDescription = photo.name
                isClickable = true
                isFocusable = true
            }
            val image = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                contentDescription = "Vorschaubild: ${photo.name}"
                setBackgroundColor(0xffdce4e4.toInt())
            }
            cell.addView(image, LinearLayout.LayoutParams(dp(100), dp(100)))
            cell.addView(TextView(this).apply {
                text = photo.name
                textSize = 12f
                maxLines = 2
            }, LinearLayout.LayoutParams(dp(100), -2))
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
                text = "Keine passenden Bilder. Wählen Sie Fotos oder indexieren Sie eine Quelle."
                contentDescription = text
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

    private fun decodeThumbnail(uri: Uri, maxDimension: Int = 480): Bitmap? = runCatching {
        val snapshot = File.createTempFile("fotoatlas-view-", ".image", cacheDir)
        try {
            val input = contentResolver.openInputStream(uri) ?: return null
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
            BitmapFactory.decodeFile(snapshot.absolutePath, options)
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

    private fun weighted() = LinearLayout.LayoutParams(0, -2, 1f)

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val PICK_FOLDER = 1
        private const val PICK_PHOTOS = 2
        private const val MAX_IMAGE_BYTES = 256L * 1024 * 1024
        private const val MAX_THUMBNAIL_BYTES = 32L * 1024 * 1024
        private const val MAX_IMAGE_PIXELS = 80_000_000L
        private const val MAX_DOCUMENTS = 50_000
        private const val MAX_DEPTH = 64
        private const val MAX_GRID_PHOTOS = 60
        @Volatile private var processCacheCleanupDone = false
    }
}
