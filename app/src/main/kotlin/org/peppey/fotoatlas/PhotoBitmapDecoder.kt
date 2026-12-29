package org.peppey.fotoatlas

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import java.io.File

internal object PhotoBitmapDecoder {
    private const val MAX_IMAGE_PIXELS = 80_000_000L

    fun decode(file: File, maxDimension: Int): Bitmap? {
        require(maxDimension > 0)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0 ||
            bounds.outWidth.toLong() * bounds.outHeight > MAX_IMAGE_PIXELS
        ) return null
        val options = BitmapFactory.Options().apply { inSampleSize = 1 }
        while (maxOf(bounds.outWidth, bounds.outHeight) / options.inSampleSize > maxDimension) {
            options.inSampleSize *= 2
        }
        return BitmapFactory.decodeFile(file.absolutePath, options)?.let { decoded ->
            val orientation = ExifInterface(file.absolutePath)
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
    }
}
