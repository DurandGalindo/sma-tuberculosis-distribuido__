"""Almacen de modelos versionados.

Dos backends con la misma interfaz:
  - S3/MinIO (si S3_ENDPOINT o S3_BUCKET estan definidos): objetos modelos/vN/<archivo>
    y un objeto 'actual.txt' con la version vigente.
  - Local (desarrollo y pruebas): carpetas MODELOS_DIR/vN y archivo actual.txt.
Cada servicio descarga la version que necesita a una cache local (CACHE_DIR).
"""
import os
import shutil
import threading

SEMILLA_DIR = os.environ.get("SEMILLA_DIR", "/app/salidas_sma")
CACHE_DIR = os.environ.get("CACHE_DIR", "/tmp/sma-cache")


def _orden(v):
    return int(v[1:])


class AlmacenLocal:
    def __init__(self, raiz=None):
        self.raiz = raiz or os.environ.get("MODELOS_DIR", "/modelos")
        os.makedirs(self.raiz, exist_ok=True)

    def versiones(self):
        return sorted((d for d in os.listdir(self.raiz)
                       if d.startswith("v") and d[1:].isdigit()), key=_orden)  # ignora las temporales

    def version_actual(self):
        p = os.path.join(self.raiz, "actual.txt")
        return open(p).read().strip() if os.path.exists(p) else None

    def fijar_actual(self, v):
        tmp = os.path.join(self.raiz, "actual.txt.tmp")
        with open(tmp, "w") as f:
            f.write(v)
        os.replace(tmp, os.path.join(self.raiz, "actual.txt"))

    def subir(self, carpeta, v):
        """Copia a una carpeta temporal y la renombra: la version aparece completa o no aparece."""
        destino = os.path.join(self.raiz, v)
        if os.path.abspath(carpeta) == os.path.abspath(destino) or os.path.exists(destino):
            return
        tmp = f"{destino}.subiendo-{os.getpid()}-{threading.get_ident()}"
        shutil.copytree(carpeta, tmp)
        try:
            os.rename(tmp, destino)
        except OSError:               # otro proceso la publico primero: es identica
            shutil.rmtree(tmp, ignore_errors=True)

    def descargar(self, v, destino):
        shutil.copytree(os.path.join(self.raiz, v), destino, dirs_exist_ok=True)


class AlmacenS3:
    def __init__(self):
        import boto3
        self.bucket = os.environ.get("S3_BUCKET", "modelos")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=os.environ.get("S3_ENDPOINT") or None,
            aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
            aws_secret_access_key=os.environ.get("S3_SECRET_KEY"),
            region_name=os.environ.get("S3_REGION", "us-east-1"),
        )
        try:
            self.s3.head_bucket(Bucket=self.bucket)
        except Exception:
            self.s3.create_bucket(Bucket=self.bucket)

    def versiones(self):
        r = self.s3.list_objects_v2(Bucket=self.bucket, Delimiter="/")
        vs = [p["Prefix"].rstrip("/") for p in r.get("CommonPrefixes", [])]
        return sorted((v for v in vs if v.startswith("v") and v[1:].isdigit()), key=_orden)

    def version_actual(self):
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key="actual.txt")
            return obj["Body"].read().decode().strip()
        except self.s3.exceptions.NoSuchKey:
            return None

    def fijar_actual(self, v):
        self.s3.put_object(Bucket=self.bucket, Key="actual.txt", Body=v.encode())

    def subir(self, carpeta, v):
        for nombre in os.listdir(carpeta):
            ruta = os.path.join(carpeta, nombre)
            if os.path.isfile(ruta):
                self.s3.upload_file(ruta, self.bucket, f"{v}/{nombre}")

    def descargar(self, v, destino):
        os.makedirs(destino, exist_ok=True)
        r = self.s3.list_objects_v2(Bucket=self.bucket, Prefix=f"{v}/")
        for o in r.get("Contents", []):
            self.s3.download_file(self.bucket, o["Key"],
                                  os.path.join(destino, os.path.basename(o["Key"])))


_almacen = None
_lock = threading.Lock()


def almacen():
    global _almacen
    with _lock:
        if _almacen is None:
            usar_s3 = os.environ.get("S3_ENDPOINT") or os.environ.get("S3_BUCKET")
            _almacen = AlmacenS3() if usar_s3 else AlmacenLocal()
        return _almacen


def reiniciar():
    """Solo para pruebas: olvida el backend elegido."""
    global _almacen
    _almacen = None


def inicializar():
    """Siembra v1 con salidas_sma/ si el almacen esta vacio."""
    a = almacen()
    actual = a.version_actual()
    if actual is None:
        # Nunca se marca como vigente una version que otro proceso puede estar subiendo:
        # cada servicio sube la semilla completa (es identica e idempotente) y recien
        # despues fija 'actual'. En S3 cada objeto se reemplaza de forma atomica.
        a.subir(SEMILLA_DIR, "v1")
        if a.version_actual() is None:
            a.fijar_actual("v1")
        actual = a.version_actual()
    return actual


def siguiente_version():
    vs = almacen().versiones()
    return f"v{_orden(vs[-1]) + 1}" if vs else "v1"


def ruta_local(v):
    """Descarga la version v a la cache (una sola vez) y devuelve la carpeta."""
    destino = os.path.join(CACHE_DIR, v)
    if not os.path.exists(destino):
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = f"{destino}.descarga-{os.getpid()}-{threading.get_ident()}"
        shutil.rmtree(tmp, ignore_errors=True)
        almacen().descargar(v, tmp)
        try:
            os.rename(tmp, destino)       # atomico; si otro proceso gano, se descarta
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
    return destino
