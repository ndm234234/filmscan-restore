"""Extracts a single file from a remote zip via HTTP Range requests, without downloading the whole archive.

python rangezip.py URL path/in/archive output/path
"""
import io
import sys
import urllib.request
import zipfile


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        resp = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.url, self.size, self.pos = resp.url, int(resp.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


url, member, dest = sys.argv[1:4]
z = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=8 << 20))
with z.open(member) as src, open(dest + ".part", "wb") as dst:
    while chunk := src.read(8 << 20):
        dst.write(chunk)
import os
os.replace(dest + ".part", dest)
print("ok:", dest)
