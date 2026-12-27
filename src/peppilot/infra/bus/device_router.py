"""Safe physical device router: Audit -> Interlock -> Idempotency -> Approval -> Execute."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from ..wetlab import guards
from ..wetlab.drivers.base import LabDeviceDriver


class DeviceRouter:
    """Single safety-enforcing gateway between AI planners and wet-lab device drivers."""

    def __init__(self, *, idempotency_db: str | Path) -> None:
        self.idempotency_db = Path(idempotency_db)
        self.idempotency_db.parent.mkdir(parents=True, exist_ok=True)
        self._drivers: dict[str, LabDeviceDriver] = {}

    def register(self, driver: LabDeviceDriver) -> None:
        self._drivers[driver.device_id] = driver

    def list_devices(self) -> list[dict[str, Any]]:
        return [
            {"device_id": d.device_id, "risk_tier": d.risk_tier, "envelope": d.envelope}
            for d in self._drivers.values()
        ]

    def get(self, device_id: str) -> LabDeviceDriver:
        if device_id not in self._drivers:
            raise KeyError(f"Unregistered lab device: {device_id}")
        return self._drivers[device_id]

    def dry_run(self, protocol: dict[str, Any]) -> dict[str, Any]:
        driver = self.get(protocol["target_device_id"])
        return driver.dry_run(protocol)

    def execute(self, protocol: dict[str, Any], *, approval_token: str) -> dict[str, Any]:
        driver = self.get(protocol["target_device_id"])

        # 1. Deterministic physical/chemical/plate/acoustic audit MUST pass first
        audit = driver.dry_run(protocol)
        if not audit["passed"]:
            raise ValueError(f"Refused device execution; protocol failed audit: {audit['violations']}")

        # 2. Fresh hardware interlock check
        snapshot = driver.check_interlock()
        max_age = float(
            (protocol.get("safety_bounds") or {}).get(
                "require_interlock_age_s", driver.envelope.get("max_interlock_age_s", 10.0)
            )
        )
        interlock = guards.hardware_interlock(
            snapshot=snapshot,
            now_s=time.time(),
            max_age_s=max_age,
            expected_source=driver.device_id,
        )
        if not interlock["interlocks_clear"]:
            raise RuntimeError(f"Hardware interlock blocked execution on {driver.device_id}: {snapshot}")

        # 3. Transactional SQLite command idempotency lock (prevents duplicate hardware actuation)
        idem = guards.command_idempotency(
            ledger_path=str(self.idempotency_db),
            key=protocol["idempotency_key"],
            command={"device_id": driver.device_id, "protocol_sha256": audit["protocol_sha256"]},
        )
        if idem["duplicate"]:
            raise RuntimeError(
                f"Duplicate idempotency_key {protocol['idempotency_key']!r} already recorded (state={idem['state']})"
            )

        # 4. Explicit approval token gate & execution
        receipt = driver.execute(protocol, approval_token=approval_token)
        guards.settle_idempotency(
            ledger_path=str(self.idempotency_db),
            key=protocol["idempotency_key"],
            state=receipt.get("status", "completed"),
        )
        return receipt

    def fetch_assay(self, device_id: str, run_id: str) -> dict[str, Any]:
        return self.get(device_id).fetch_assay(run_id)
