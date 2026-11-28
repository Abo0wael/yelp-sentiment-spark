package yelp.dashboard;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Local file system for Spark on Windows without Hadoop's native binaries.
 *
 * Hadoop 3.4 (bundled with Spark 4.0) lists local directories through
 * NativeIO.Windows.access0, which needs hadoop.dll. Apache does not publish that
 * library for Windows, so a plain Windows machine cannot even read a saved
 * PipelineModel. This class lists and stats files with java.io instead and treats
 * permission changes as no-ops. It is enabled only on Windows, through
 * spark.hadoop.fs.file.impl (see engines/spark_model.py).
 *
 * Like Hadoop's own LocalFileSystem it is the checksum wrapper around a raw local
 * file system, because parts of Hadoop cast the "file" scheme to LocalFileSystem.
 */
public class WindowsLocalFileSystem extends LocalFileSystem {

    public WindowsLocalFileSystem() {
        super(new Raw());
    }

    /** The raw file system: java.io listing and status, no native calls. */
    public static class Raw extends RawLocalFileSystem {

        @Override
        public FileStatus[] listStatus(Path path) throws IOException {
            File local = pathToFile(path);
            if (!local.exists()) {
                throw new FileNotFoundException("File " + path + " does not exist");
            }
            if (!local.isDirectory()) {
                return new FileStatus[] {status(local, path)};
            }
            String[] names = local.list();
            if (names == null) {
                throw new IOException("Cannot list directory " + path);
            }
            List<FileStatus> out = new ArrayList<>(names.length);
            for (String name : names) {
                out.add(status(new File(local, name), new Path(path, name)));
            }
            return out.toArray(new FileStatus[0]);
        }

        @Override
        public FileStatus getFileStatus(Path path) throws IOException {
            File local = pathToFile(path);
            if (!local.exists()) {
                throw new FileNotFoundException("File " + path + " does not exist");
            }
            return status(local, path);
        }

        @Override
        public void setPermission(Path path, FsPermission permission) {
            // Windows ACLs are not POSIX permissions; nothing to do.
        }

        @Override
        public void setOwner(Path path, String user, String group) {
            // Not applicable on Windows.
        }

        private FileStatus status(File file, Path path) {
            Path qualified = path.makeQualified(getUri(), getWorkingDirectory());
            boolean dir = file.isDirectory();
            return new FileStatus(dir ? 0 : file.length(), dir, 1, getDefaultBlockSize(qualified),
                    file.lastModified(), 0, FsPermission.getDefault(), System.getProperty("user.name"), "",
                    qualified);
        }
    }
}
