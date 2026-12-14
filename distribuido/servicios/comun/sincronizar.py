"""Mantiene CACHE_DIR/actual apuntando a la version vigente (lo usa el frontend Streamlit).

    python -m servicios.comun.sincronizar          # una vez
    python -m servicios.comun.sincronizar --loop   # cada 15 s
"""
import os
import sys
import time

from servicios.comun.almacen import CACHE_DIR, almacen, inicializar, ruta_local


def sincronizar():
    v = almacen().version_actual() or inicializar()
    ruta_local(v)
    enlace = os.path.join(CACHE_DIR, "actual")
    tmp = enlace + ".tmp"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(v, tmp)
    os.replace(tmp, enlace)
    return v


if __name__ == "__main__":
    print("version vigente:", sincronizar(), flush=True)
    while "--loop" in sys.argv:
        time.sleep(15)
        try:
            sincronizar()
        except Exception as e:
            print("sincronizacion fallida:", e, flush=True)
