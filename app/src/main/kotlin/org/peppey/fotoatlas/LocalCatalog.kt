package org.peppey.fotoatlas

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.net.Uri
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
    val photoCount: Int,
)

internal class LocalCatalog(context: Context) :
    SQLiteOpenHelper(context, "fotoatlas-local.db", null, 1) {

    override fun onConfigure(db: SQLiteDatabase) {
        db.setForeignKeyConstraintsEnabled(true)
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE sources (
                uri TEXT PRIMARY KEY NOT NULL,
                source_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL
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
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit

    @Synchronized
    fun addSource(uri: Uri, name: String): String {
        val encoded = uri.toString()
        val id = SourceIdentity.stableId(encoded)
        writableDatabase.insertWithOnConflict(
            "sources",
            null,
            ContentValues().apply {
                put("uri", encoded)
                put("source_id", id)
                put("name", name.take(256))
            },
            SQLiteDatabase.CONFLICT_IGNORE,
        )
        writableDatabase.update(
            "sources",
            ContentValues().apply { put("name", name.take(256)) },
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
            """SELECT s.uri, s.source_id, s.name, COUNT(p.uri)
               FROM sources s LEFT JOIN photos p ON p.source_uri=s.uri
               GROUP BY s.uri ORDER BY s.name COLLATE NOCASE""",
            null,
        ).use { cursor ->
            while (cursor.moveToNext()) {
                records += SourceRecord(
                    cursor.getString(0),
                    cursor.getString(1),
                    cursor.getString(2),
                    cursor.getInt(3),
                )
            }
        }
        return records
    }

    @Synchronized
    fun photos(query: String = "", year: Int? = null, limit: Int = 60): List<PhotoRecord> {
        require(limit in 1..500)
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
}
