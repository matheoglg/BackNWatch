"""Convierte las predicciones de cada frame en avisos, usando el tiempo real.
Se tolera un estado distinto por poco tiempo (`tolerancia`) antes de reiniciar el
conteo, así un frame mal clasificado no corta un aviso (el error de la Prueba 2).
"""
class Contador:
    def __init__(self, estado_malo, segundos, tolerancia=0.5):
        self.estado_malo = estado_malo
        self.segundos = segundos
        self.tolerancia = tolerancia
        self.inicio = None # cuándo empezó el estado malo
        self.ultimo_malo = None # última vez que se vio el estado malo
        self.avisado = False

    def actualizar(self, estado, t):
        """Devuelve True una sola vez, cuando el estado malo dura `segundos`."""
        if estado == self.estado_malo:
            if self.inicio is None:
                self.inicio = t
            self.ultimo_malo = t
        elif self.inicio is not None and t - self.ultimo_malo > self.tolerancia:
            self.inicio, self.avisado = None, False
        if self.inicio is not None and not self.avisado and t - self.inicio >= self.segundos:
            self.avisado = True
            return True
        return False
    
    def duracion(self, t):
        return 0.0 if self.inicio is None else t - self.inicio
    
class Avisador:
    def __init__(self, seg_ojos=2, seg_postura=5):
        self.ojos = Contador("cerrados", seg_ojos)
        self.postura = Contador("inclinada", seg_postura)

    def actualizar(self, ojos, postura, t):
        avisos = []
        if self.ojos.actualizar(ojos, t):
            avisos.append("ALERTA: te estás quedando dormido")
        if self.postura.actualizar(postura, t):
            avisos.append("AVISO: corrige tu postura")
        return avisos