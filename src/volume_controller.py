from __future__ import annotations


class VolumeController:
    """Windows master volume & mute controller via pycaw with graceful fallback."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.available = False
        self._endpoint = None
        self._virtual_percent = 50
        self._virtual_muted = False

        if not self.enabled:
            return

        try:
            import comtypes

            try:
                comtypes.CoInitialize()
            except Exception:
                pass

            from ctypes import POINTER, cast

            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            device = AudioUtilities.GetSpeakers()
            if hasattr(device, "EndpointVolume") and device.EndpointVolume is not None:
                self._endpoint = device.EndpointVolume
            else:
                interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._endpoint = cast(interface, POINTER(IAudioEndpointVolume))

            self.available = True
            self._virtual_percent = self.get_volume_percent()
            self._virtual_muted = self.is_muted()
        except Exception:
            self._endpoint = None
            self.available = False

    def get_volume_percent(self) -> int:
        if self.available and self._endpoint is not None:
            try:
                scalar = float(self._endpoint.GetMasterVolumeLevelScalar())
                self._virtual_percent = int(round(max(0.0, min(1.0, scalar)) * 100.0))
            except Exception:
                pass
        return self._virtual_percent

    def set_volume_percent(self, percent: float) -> int:
        clamped = int(round(max(0.0, min(100.0, percent))))
        self._virtual_percent = clamped
        if self.available and self._endpoint is not None:
            try:
                self._endpoint.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            except Exception:
                pass
        return clamped

    def is_muted(self) -> bool:
        if self.available and self._endpoint is not None:
            try:
                self._virtual_muted = bool(self._endpoint.GetMute())
            except Exception:
                pass
        return self._virtual_muted

    def toggle_mute(self) -> bool:
        new_state = not self.is_muted()
        self._virtual_muted = new_state
        if self.available and self._endpoint is not None:
            try:
                self._endpoint.SetMute(int(new_state), None)
            except Exception:
                pass
        return new_state
