package org.peppey.fotoatlas

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.net.Uri
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.LocalDate
import java.time.ZoneOffset
import java.util.concurrent.CancellationException

internal data class PhotoRecord(
    val uri: String,
    val name: String,
    val modified: Long?,
    val size: Long?,
    val sha256: String,
)

internal data class SourceRecord(
    val uri: String,
    val id: String,
    val name: String,
    val type: String,
    val photoCount: Int,
)

internal data class StoredPhotoVector(val photo: PhotoRecord, val vector: FloatArray)

internal class LocalCatalog(context: Context) :
    SQLiteOpenHelper(context, "fotoatlas-local.db", null, 3) {

    override fun onConfigure(db: SQLiteDatabase) {
        db.setForeignKeyConstraintsEnabled(true)
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE sources (
                uri TEXT PRIMARY KEY NOT NULL,
                source_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'device'
            )""",
        )
        db.execSQL(
            """CREATE TABLE photos (
                uri TEXT PRIMARY KEY NOT NULL,
                source_uri TEXT NOT NULL REFERENCES sources(uri) ON DELETE CASCADE,
                name TEXT NOT NULL,
                modified INTEGER,
                size INTEGER,
                sha256 TEXT NOT NULL
            )""",
        )
        db.execSQL("CREATE INDEX photos_source ON photos(source_uri)")
        createEmbeddingsTable(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) createEmbeddingsTable(db)
        if (oldVersion < 3) {
            db.execSQL("ALTER TABLE sources ADD COLUMN source_type TEXT NOT NULL DEFAULT 'device'")
        }
    }

    private fun createEmbeddingsTable(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE embeddings (
                photo_uri TEXT NOT NULL REFERENCES photos(uri) ON DELETE CASCADE,
                profile_hash TEXT NOT NULL,
                photo_sha256 TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY(photo_uri, profile_hash)
            )""",
        )
        db.execSQL("CREATE INDEX embeddings_profile ON embeddings(profile_hash)")
    }

    @Synchronized
    fun addSource(uri: Uri, name: String, type: String = SOURCE_DEVICE): String {
        require(type in setOf(SOURCE_DEVICE, SOURCE_DOCUMENT_PROVIDER, SOURCE_SMB))
        val encoded = uri.toString()
        val id = SourceIdentity.stableId(encoded)
        writableDatabase.insertWithOnConflict(
            "sources",
            null,
            ContentValues().apply {
                put("uri", encoded)
                put("source_id", id)
                put("name", name.take(256))
                put("source_type", type)
            },
            SQLiteDatabase.CONFLICT_IGNORE,
        )
        writableDatabase.update(
            "sources",
            ContentValues().apply {
                put("name", name.take(256))
                put("source_type", type)
            },
            "uri=?",
            arrayOf(encoded),
        )
        return id
    }

    @Synchronized
    fun renameSource(uri: Uri, name: String) {
        writableDatabase.update(
            "sources",
            ContentValues().apply { put("name", name.take(256)) },
            "uri=?",
            arrayOf(uri.toString()),
        )
    }

    @Synchronized
    fun addPhoto(sourceUri: Uri, record: PhotoRecord) {
        writableDatabase.insertWithOnConflict(
            "photos",
            null,
            ContentValues().apply {
                put("uri", record.uri)
                put("source_uri", sourceUri.toString())
                put("name", record.name.take(512))
                record.modified?.let { put("modified", it) }
                record.size?.let { put("size", it) }
                put("sha256", record.sha256)
            },
            SQLiteDatabase.CONFLICT_REPLACE,
        )
    }

    @Synchronized
    fun unchanged(uri: Uri, size: Long?, modified: Long?, name: String): Boolean {
        if (size == null || modified == null) return false
        readableDatabase.rawQuery(
            "SELECT size, modified, name FROM photos WHERE uri=?",
            arrayOf(uri.toString()),
        ).use { cursor ->
            return cursor.moveToFirst() &&
                !cursor.isNull(0) && cursor.getLong(0) == size &&
                !cursor.isNull(1) && cursor.getLong(1) == modified &&
                cursor.getString(2) == name.take(512)
        }
    }

    @Synchronized
    fun photo(uri: Uri): PhotoRecord? {
        readableDatabase.rawQuery(
            "SELECT uri, name, modified, size, sha256 FROM photos WHERE uri=?",
            arrayOf(uri.toString()),
        ).use { cursor ->
            if (!cursor.moveToFirst()) return null
            return PhotoRecord(
                cursor.getString(0),
                cursor.getString(1),
                if (cursor.isNull(2)) null else cursor.getLong(2),
                if (cursor.isNull(3)) null else cursor.getLong(3),
                cursor.getString(4),
            )
        }
    }

    @Synchronized
    fun hasEmbedding(uri: Uri, profileHash: String, photoHash: String): Boolean {
        readableDatabase.rawQuery(
            """SELECT 1 FROM embeddings
               WHERE photo_uri=? AND profile_hash=? AND photo_sha256=?""",
            arrayOf(uri.toString(), profileHash, photoHash),
        ).use { return it.moveToFirst() }
    }

    @Synchronized
    fun saveEmbedding(uri: String, profileHash: String, photoHash: String, vector: FloatArray) {
        require(profileHash.matches(Regex("[0-9a-f]{64}")))
        require(photoHash.matches(Regex("[0-9a-f]{64}")))
        val normalized = VectorMath.normalize(vector)
        val values = ByteBuffer.allocate(normalized.size * Float.SIZE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
            .apply { asFloatBuffer().put(normalized) }
            .array()
        writableDatabase.insertWithOnConflict(
            "embeddings",
            null,
            ContentValues().apply {
                put("photo_uri", uri)
                put("profile_hash", profileHash)
                put("photo_sha256", photoHash)
                put("dimensions", normalized.size)
                put("vector", values)
            },
            SQLiteDatabase.CONFLICT_REPLACE,
        )
    }

    @Synchronized
    fun vectors(profileHash: String, limit: Int = 10_000): List<StoredPhotoVector> {
        require(limit in 1..10_000)
        val result = mutableListOf<StoredPhotoVector>()
        readableDatabase.rawQuery(
            """SELECT p.uri, p.name, p.modified, p.size, p.sha256, e.dimensions, e.vector
               FROM embeddings e JOIN photos p ON p.uri=e.photo_uri
               WHERE e.profile_hash=? AND e.photo_sha256=p.sha256
               ORDER BY p.name COLLATE NOCASE LIMIT ?""",
            arrayOf(profileHash, limit.toString()),
        ).use { cursor ->
            while (cursor.moveToNext()) {
                val dimensions = cursor.getInt(5)
                val bytes = cursor.getBlob(6)
                if (dimensions !in 1..4096 || bytes.size != dimensions * Float.SIZE_BYTES) continue
                val vector = FloatArray(dimensions)
                ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(vector)
                val normalized = runCatching { VectorMath.normalize(vector) }.getOrNull() ?: continue
                result += StoredPhotoVector(
                    PhotoRecord(
                        cursor.getString(0),
                        cursor.getString(1),
                        if (cursor.isNull(2)) null else cursor.getLong(2),
                        if (cursor.isNull(3)) null else cursor.getLong(3),
                        cursor.getString(4),
                    ),
                    normalized,
                )
            }
        }
        return result
    }

    @Synchronized
    fun embeddingProgress(profileHash: String): Pair<Int, Int> {
        readableDatabase.rawQuery(
            """SELECT COUNT(p.uri), COUNT(e.photo_uri)
               FROM photos p LEFT JOIN embeddings e
                 ON e.photo_uri=p.uri AND e.profile_hash=? AND e.photo_sha256=p.sha256""",
            arrayOf(profileHash),
        ).use { cursor ->
            check(cursor.moveToFirst())
            return cursor.getInt(1) to cursor.getInt(0)
        }
    }

    @Synchronized
    fun removeMissingPhotos(
        sourceUri: Uri,
        seenUris: Set<String>,
        isCancelled: () -> Boolean,
        commitIfActive: (commitTransaction: () -> Unit) -> Boolean,
    ): Int {
        val db = writableDatabase
        db.beginTransaction()
        try {
            val missing = mutableListOf<String>()
            db.rawQuery(
                "SELECT uri FROM photos WHERE source_uri=?",
                arrayOf(sourceUri.toString()),
            ).use { cursor ->
                while (cursor.moveToNext()) {
                    if (isCancelled()) throw CancellationException("Indexing cancelled")
                    val photoUri = cursor.getString(0)
                    if (photoUri !in seenUris) missing += photoUri
                }
            }
            missing.forEach {
                if (isCancelled()) throw CancellationException("Indexing cancelled")
                db.delete("photos", "uri=?", arrayOf(it))
            }
            if (!commitIfActive {
                    db.setTransactionSuccessful()
                    db.endTransaction()
                }
            ) {
                throw CancellationException("Indexing cancelled")
            }
            return missing.size
        } finally {
            if (db.inTransaction()) db.endTransaction()
        }
    }

    @Synchronized
    fun sources(): List<SourceRecord> {
        val records = mutableListOf<SourceRecord>()
        readableDatabase.rawQuery(
            """SELECT s.uri, s.source_id, s.name, s.source_type, COUNT(p.uri)
               FROM sources s LEFT JOIN photos p ON p.source_uri=s.uri
               GROUP BY s.uri ORDER BY s.name COLLATE NOCASE""",
            null,
        ).use { cursor ->
            while (cursor.moveToNext()) {
                records += SourceRecord(
                    cursor.getString(0),
                    cursor.getString(1),
                    cursor.getString(2),
                    cursor.getString(3),
                    cursor.getInt(4),
                )
            }
        }
        return records
    }

    @Synchronized
    fun photos(query: String = "", year: Int? = null, limit: Int = 60): List<PhotoRecord> {
        require(limit in 1..10_000)
        val clauses = mutableListOf<String>()
        val args = mutableListOf<String>()
        if (query.isNotBlank()) {
            clauses += "name LIKE ? ESCAPE '\\'"
            args += "%${query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")}%"
        }
        if (year != null) {
            clauses += "modified >= ? AND modified < ?"
            args += LocalDate.of(year, 1, 1).atStartOfDay(ZoneOffset.UTC)
                .toInstant().toEpochMilli().toString()
            args += LocalDate.of(year + 1, 1, 1).atStartOfDay(ZoneOffset.UTC)
                .toInstant().toEpochMilli().toString()
        }
        args += limit.toString()
        val where = if (clauses.isEmpty()) "" else "WHERE ${clauses.joinToString(" AND ")}"
        val records = mutableListOf<PhotoRecord>()
        readableDatabase.rawQuery(
            "SELECT uri, name, modified, size, sha256 FROM photos $where ORDER BY name COLLATE NOCASE LIMIT ?",
            args.toTypedArray(),
        ).use { cursor ->
            while (cursor.moveToNext()) {
                records += PhotoRecord(
                    uri = cursor.getString(0),
                    name = cursor.getString(1),
                    modified = if (cursor.isNull(2)) null else cursor.getLong(2),
                    size = if (cursor.isNull(3)) null else cursor.getLong(3),
                    sha256 = cursor.getString(4),
                )
            }
        }
        return records
    }

    @Synchronized
    fun removeSource(uri: Uri) {
        writableDatabase.delete("sources", "uri=?", arrayOf(uri.toString()))
    }

    companion object {
        const val SOURCE_DEVICE = "device"
        const val SOURCE_DOCUMENT_PROVIDER = "document-provider"
        const val SOURCE_SMB = "smb"
    }
}
