# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""App-level Terms & Conditions (domain, no Qt).

The Terms gate runs on first launch, before the main window is shown. The
user must agree to TERMS_VERSION once per installation; the acceptance is
persisted by ConsentStore in terms.json (sha256 fingerprint of the combined
ES+EN texts + timestamp). Any change to either text re-triggers the gate,
and any new version bumps the record key, re-asking again. The dialog shows
the text matching the active language (``terms_text``), falling back to
English.

This is a legal consent record, not a copy-protection mechanism: the core is
open source under GPL-3.0-or-later. Third-party extensions integrated as
derivative works must comply with GPL. Contributors retain authorship and
control of their own work: the author does not relicense a third-party
contribution to commercial terms without written consent. See CLA.md.

Liability notes: the core nodes were developed with AI assistance and their
outputs must be verified by a qualified professional before operational use;
products carry embedded provenance metadata for traceability and auditability
(outputs created by the user belong to the user and are not subject to GPL
copyleft restrictions on redistribution); users hold the author harmless for
damage arising from their own use.
"""

TERMS_VERSION = "v6"

TERMS_TEXT_ES = (
    "LynceusScan — Términos y Condiciones.\n\n"
    "Este software es software libre: su núcleo (core) se distribuye bajo la "
    "Licencia Pública General de GNU, versión 3 o posterior "
    "(GPL-3.0-or-later). Usted puede copiarlo, modificarlo y redistribuirlo "
    "de acuerdo con los términos de esa licencia.\n\n"
    "Extensiones de terceros que se integren a LynceusScan como obras "
    "derivadas del núcleo GPL deben distribuirse bajo GPL-3.0-or-later o "
    "una licencia compatible.\n\n"
    "Contribuciones de terceros: quien contribuye conserva la autoría de su "
    "trabajo y su crédito en el material derivado. El autor no relicenciará "
    "una contribución de terceros a términos comerciales sin el "
    "consentimiento escrito de su autor; dicha relicencia se negocia por "
    "cada contribución. Consulte LICENSE y CLA.md para más información.\n\n"
    "Metadatos de procedencia y propiedad de los resultados: los archivos "
    "generados por el usuario pertenecen íntegramente al usuario y no están "
    "sujetos a las restricciones de la GPL-3.0 al distribuirse o utilizarse "
    "(conforme a la sección 2 de la GPL-3.0). Para facilitar la trazabilidad "
    "y auditoría técnica, el software incrusta metadatos de procedencia "
    "informativos (etiqueta lynceus_provenance en GeoTIFF, cabecera y VLR en "
    "LAS/LAZ, tablas gpkg_metadata en GeoPackage, sidecar <archivo>.meta.json), "
    "que el usuario puede conservar o modificar libremente bajo su propia "
    "responsabilidad.\n\n"
    "Asistencia de inteligencia artificial: los nodos del núcleo fueron "
    "desarrollados con asistencia de inteligencia artificial. Los productos "
    "y métricas que genera el software son estimaciones técnicas: deben ser "
    "analizados y verificados por un profesional calificado antes de "
    "cualquier uso operativo, legal o comercial (por ejemplo, valoración "
    "forestal). El autor no responde por decisiones tomadas sobre "
    "resultados no verificados.\n\n"
    "Sus creaciones: usted conserva los derechos sobre los proyectos, datos "
    "y resultados generados con el software. Si distribuye extensiones o "
    "modificaciones que derivan del núcleo GPL, se aplican las condiciones "
    "de la licencia GPL-3.0-or-later (o las acordadas en CLA.md).\n\n"
    "Identidad del operador: si configura un nombre u organización en "
    "Preferencias → Operador, esa identidad se incrusta en los metadatos de "
    "procedencia de los productos que genere; usted es responsable de su "
    "veracidad.\n\n"
    "Responsabilidad: usted usa el software bajo su propia responsabilidad "
    "y mantendrá indemne al autor frente a reclamos, daños o gastos "
    "derivados de su uso, sus modificaciones, sus redistribuciones o las "
    "decisiones tomadas con los productos generados. En ningún caso el "
    "autor responderá por daños indirectos, incidentales o consecuentes, ni "
    "por el uso indebido del software.\n\n"
    "El software se entrega \"as is\", sin garantía alguna, expresa o "
    "implícita, incluida —sin limitación— la garantía de idoneidad para un "
    "fin particular. El autor no será responsable por daños derivados del "
    "uso del software.\n\n"
    "Estos términos son un aviso informativo y registro de consentimiento "
    "sobre exención de responsabilidad y metadatos; no añaden restricciones "
    "sobre los derechos que la GPL-3.0 le otorga sobre el software."
)

TERMS_TEXT_EN = (
    "LynceusScan — Terms & Conditions.\n\n"
    "This software is free software: its core is distributed under the GNU "
    "General Public License, version 3 or later (GPL-3.0-or-later). You may "
    "copy, modify and redistribute it under the terms of that license.\n\n"
    "Third-party extensions integrated into LynceusScan as derivative works "
    "of the GPL core must be distributed under GPL-3.0-or-later or a "
    "compatible license.\n\n"
    "Third-party contributions: contributors retain authorship of their work "
    "and credit in derived material. The author will not relicense a "
    "third-party contribution under commercial terms without its author's "
    "written consent; such relicensing is negotiated per contribution. See "
    "LICENSE and CLA.md for details.\n\n"
    "Provenance metadata and ownership of outputs: files generated by the "
    "user belong entirely to the user and are NOT subject to GPL-3.0 "
    "copyleft restrictions when redistributed or used (consistent with "
    "GPL-3.0 section 2). To support technical traceability and auditability, "
    "the software embeds informational provenance metadata (the "
    "lynceus_provenance tag in GeoTIFF, header and VLR records in LAS/LAZ, "
    "gpkg_metadata tables in GeoPackage, <file>.meta.json sidecars), which "
    "the user may freely keep or modify at their own discretion.\n\n"
    "AI assistance: the core nodes were developed with AI assistance. The "
    "products and metrics produced by the software are technical estimates: "
    "they must be reviewed and verified by a qualified professional before "
    "any operational, legal or commercial use (for example, timber "
    "valuation). The author is not liable for decisions made on unverified "
    "outputs.\n\n"
    "Your creations: you retain full rights over your projects, data and "
    "outputs generated with the software. If you distribute extensions or "
    "modifications derived from the GPL core, GPL-3.0-or-later terms apply "
    "(or those agreed under CLA.md).\n\n"
    "Operator identity: if you configure a name or organization in "
    "Preferences → Operator, that identity is embedded in the provenance "
    "metadata of the products you generate; you are responsible for its "
    "accuracy.\n\n"
    "Liability: you use the software at your own risk and shall hold the "
    "author harmless against claims, damages or expenses arising from your "
    "use, your modifications, your redistributions or decisions made with "
    "generated products. In no event shall the author be liable for "
    "indirect, incidental or consequential damages, or for misuse of the "
    "software.\n\n"
    "The software is provided \"as is\", without warranty of any kind, "
    "express or implied, including — without limitation — the warranty of "
    "fitness for a particular purpose. The author shall not be liable for "
    "damages arising from the use of the software.\n\n"
    "These terms serve as an informational notice and consent record "
    "regarding warranty disclaimer and provenance metadata; they impose no "
    "additional restrictions on the rights granted to you by GPL-3.0."
)

# Backwards-compatible alias: the Spanish text (v4 and earlier were ES-only).
TERMS_TEXT = TERMS_TEXT_ES

TERMS_TEXTS = {"es": TERMS_TEXT_ES, "en": TERMS_TEXT_EN}


def terms_text(lang: str | None = None) -> str:
    """Terms text for a language code (exact match, else English)."""
    return TERMS_TEXTS.get((lang or "").lower(), TERMS_TEXT_EN)


def terms_blob() -> str:
    """Combined ES+EN texts: the single fingerprint covers both languages."""
    return TERMS_TEXT_ES + "\n\x00\n" + TERMS_TEXT_EN
