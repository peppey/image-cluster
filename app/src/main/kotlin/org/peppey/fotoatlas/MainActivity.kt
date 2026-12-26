package org.peppey.fotoatlas

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.database.Cursor
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
    private data class DocumentMetadata(
        val name: String?,
        val modified: Long?,
        val size: Long?,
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
    private val thumbnailWorker = Executors.newFixedThreadPool(2)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        catalog = LocalCatalog(this)
        setContentView(createScreen())
        refreshSources()
        refreshPhotos()
    }

    override fun onDestroy() {
        stopped.set(true)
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
        page.addView(TextView(this).apply {
            text = "Fotoatlas"
            textSize = 28f
            setTextColor(0xff172c36.toInt())
            contentDescription = "Fotoatlas, lokale Fotos"
        })
        page.addView(TextView(this).apply {
            text = "Offline · nur lesen · Originale bleiben auf dem Gerät"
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
            if (scanning.get()) stopped.set(true) else indexSources()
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

    private fun addSelectedSource(uri: Uri, result: Intent, folder: Boolean) {
        val readGrant = result.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION
        if (readGrant == 0 ||
            (result.flags and Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION) == 0
        ) {
            status.text = "Dieser Anbieter erlaubt keinen dauerhaften Lesezugriff. Wählen Sie eine andere Quelle."
            status.contentDescription = status.text
            return
        }
        if (runCatching { contentResolver.takePersistableUriPermission(uri, readGrant) }.isFailure) {
            status.text = "Der dauerhafte Lesezugriff konnte nicht gesichert werden. Quelle wurde nicht hinzugefügt."
            status.contentDescription = status.text
            return
        }
        val name = queryName(uri) ?: if (folder) "Ausgewählter Ordner" else "Ausgewähltes Foto"
        catalog.addSource(uri, name)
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
        runCatching { contentResolver.releasePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        refreshSources()
        refreshPhotos()
    }

    private fun indexSources() {
        if (!scanning.compareAndSet(false, true)) {
            stopped.set(true)
            return
        }
        stopped.set(false)
        indexButton.text = "Index stoppen"
        status.text = "Indexierung läuft …"
        status.contentDescription = status.text
        worker.execute {
            var indexed = 0
            var skipped = 0
            var failed = 0
            var cancelled = false
            for (source in catalog.sources()) {
                if (stopped.get()) {
                    cancelled = true
                    break
                }
                val uri = Uri.parse(source.uri)
                try {
                    val documents = if (DocumentsContract.isTreeUri(uri)) treeDocuments(uri) else listOf(uri)
                    for (document in documents) {
                        if (stopped.get()) {
                            cancelled = true
                            break
                        }
                        try {
                            if (!isImage(document)) continue
                            val metadata = queryMetadata(document)
                            if (catalog.unchanged(document, metadata?.size, metadata?.modified)) {
                                skipped++
                                continue
                            }
                            val name = metadata?.name ?: "Bild"
                            val stream = contentResolver.openInputStream(document)
                                ?: throw IllegalStateException("Unavailable document")
                            val hash = stream.use { SourceIdentity.sha256(it, MAX_IMAGE_BYTES) }
                            catalog.addPhoto(
                                sourceUri = uri,
                                PhotoRecord(document.toString(), name, metadata?.modified, metadata?.size, hash),
                            )
                            indexed++
                        } catch (_: Exception) {
                            failed++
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
                } catch (_: Exception) {
                    failed++
                }
                if (cancelled) break
            }
            val wasCancelled = cancelled || stopped.get()
            scanning.set(false)
            if (!isFinishing && !isDestroyed) runOnUiThread {
                status.text = if (wasCancelled) {
                    "Angehalten. Bereits gespeicherte Einträge bleiben erhalten."
                } else {
                    "Fertig · indexiert: $indexed · unverändert: $skipped · nicht lesbar: $failed. Nicht erreichbare Bilder wurden nicht gelöscht."
                }
                status.contentDescription = status.text
                indexButton.text = "Indexieren"
                refreshSources()
                refreshPhotos()
            }
        }
    }

    private fun treeDocuments(treeUri: Uri): List<Uri> {
        val result = mutableListOf<Uri>()
        val visited = mutableSetOf<String>()
        val pending = ArrayDeque<Pair<String, Int>>()
        pending.add(DocumentsContract.getTreeDocumentId(treeUri) to 0)
        while (pending.isNotEmpty() && result.size < MAX_DOCUMENTS && visited.size < MAX_DOCUMENTS) {
            val (parentId, depth) = pending.removeFirst()
            if (depth > MAX_DEPTH) continue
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
            ) ?: throw IllegalStateException("Folder provider unavailable")
            cursor.use {
                val idColumn = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val mimeColumn = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                while (cursor.moveToNext()) {
                    val id = cursor.getString(idColumn) ?: continue
                    if (!visited.add(id)) continue
                    val mime = cursor.getString(mimeColumn)
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                        pending.add(id to depth + 1)
                    } else {
                        result += DocumentsContract.buildDocumentUriUsingTree(treeUri, id)
                    }
                }
            }
        }
        if (pending.isNotEmpty()) throw IllegalStateException("Folder scan limit reached")
        return result
    }

    private fun isImage(uri: Uri): Boolean {
        val mime = contentResolver.getType(uri)
        return mime?.startsWith("image/") == true
    }

    private fun queryName(uri: Uri): String? = queryMetadata(uri)?.name

    private fun queryMetadata(uri: Uri): DocumentMetadata? =
        contentResolver.query(
            uri,
            arrayOf(
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_LAST_MODIFIED,
                DocumentsContract.Document.COLUMN_SIZE,
            ),
            null,
            null,
            null,
        )?.use { cursor ->
            if (!cursor.moveToFirst()) return@use null
            DocumentMetadata(
                cursor.string(DocumentsContract.Document.COLUMN_DISPLAY_NAME),
                cursor.long(DocumentsContract.Document.COLUMN_LAST_MODIFIED),
                cursor.long(DocumentsContract.Document.COLUMN_SIZE),
            )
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
        val photos = catalog.photos(searchInput.text.toString(), year).take(MAX_GRID_PHOTOS)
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
            status.text = "Noch keine passenden Bilder. Wählen Sie Fotos oder indexieren Sie eine Quelle."
            status.contentDescription = status.text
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
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0 ||
            bounds.outWidth.toLong() * bounds.outHeight > MAX_IMAGE_PIXELS
        ) return null
        val options = BitmapFactory.Options()
        while (maxOf(bounds.outWidth, bounds.outHeight) / options.inSampleSize > maxDimension) {
            options.inSampleSize *= 2
        }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
    }.getOrNull()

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
        private const val MAX_IMAGE_PIXELS = 80_000_000L
        private const val MAX_DOCUMENTS = 50_000
        private const val MAX_DEPTH = 64
        private const val MAX_GRID_PHOTOS = 60
    }
}
