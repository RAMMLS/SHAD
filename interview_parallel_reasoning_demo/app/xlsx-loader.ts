"use client";

import { strFromU8, unzipSync } from "fflate";

type CellValue = string | number | boolean | null;

function columnIndex(reference: string) {
  const letters = reference.match(/[A-Z]+/i)?.[0]?.toUpperCase() ?? "A";
  return [...letters].reduce((value, letter) => value * 26 + letter.charCodeAt(0) - 64, 0) - 1;
}

function xml(bytes: Uint8Array | undefined) {
  if (!bytes) throw new Error("В книге не хватает служебного XML-файла");
  return new DOMParser().parseFromString(strFromU8(bytes), "application/xml");
}

function nodes(parent: Document | Element, localName: string) {
  return [...parent.getElementsByTagNameNS("*", localName)];
}

function sharedStrings(files: Record<string, Uint8Array>) {
  if (!files["xl/sharedStrings.xml"]) return [];
  return nodes(xml(files["xl/sharedStrings.xml"]), "si").map((item) =>
    nodes(item, "t").map((text) => text.textContent ?? "").join(""),
  );
}

function sheetPaths(files: Record<string, Uint8Array>) {
  const workbook = xml(files["xl/workbook.xml"]);
  const relationships = xml(files["xl/_rels/workbook.xml.rels"]);
  const targets = new Map(
    nodes(relationships, "Relationship").map((item) => [
      item.getAttribute("Id") ?? "",
      item.getAttribute("Target") ?? "",
    ]),
  );
  return new Map(
    nodes(workbook, "sheet").map((sheet) => {
      const id = sheet.getAttribute("r:id") ?? sheet.getAttributeNS("http://schemas.openxmlformats.org/officeDocument/2006/relationships", "id") ?? "";
      const target = targets.get(id)?.replace(/^\//, "") ?? "";
      return [sheet.getAttribute("name") ?? "", target.startsWith("xl/") ? target : `xl/${target}`];
    }),
  );
}

function readCell(cell: Element, strings: string[]): CellValue {
  const type = cell.getAttribute("t");
  const raw = nodes(cell, "v")[0]?.textContent ?? "";
  if (type === "s") return strings[Number(raw)] ?? "";
  if (type === "inlineStr") return nodes(cell, "t").map((node) => node.textContent ?? "").join("");
  if (type === "b") return raw === "1";
  if (type === "str") return raw;
  if (raw === "") return null;
  const number = Number(raw);
  return Number.isFinite(number) ? number : raw;
}

function sheetRows(files: Record<string, Uint8Array>, path: string, strings: string[]) {
  const document = xml(files[path]);
  return nodes(document, "row").map((row) => {
    const values: CellValue[] = [];
    for (const cell of nodes(row, "c")) {
      values[columnIndex(cell.getAttribute("r") ?? "A1")] = readCell(cell, strings);
    }
    return values;
  });
}

function asRecords(rows: CellValue[][]) {
  if (rows.length < 2) return [];
  const headers = rows[0].map((value) => String(value ?? "").trim());
  return rows.slice(1).filter((row) => row.some((value) => value !== null && value !== undefined && value !== "")).map((row) =>
    Object.fromEntries(headers.map((header, index) => [header, row[index] ?? null]).filter(([header]) => header)),
  );
}

export async function readBenchmarkWorkbook(file: File) {
  const files = unzipSync(new Uint8Array(await file.arrayBuffer()));
  const paths = sheetPaths(files);
  const strings = sharedStrings(files);
  const read = (names: string[]) => {
    const name = names.find((candidate) => paths.has(candidate));
    if (!name) throw new Error(`Не найден лист: ${names[0]}`);
    return asRecords(sheetRows(files, paths.get(name)!, strings));
  };
  return {
    training_history: read(["История_обучения", "training_history"]),
    evaluation_history: read(["Оценка_чекпоинтов", "evaluation_history"]),
  };
}
