# Next.js SPA — OCR extraction UI

A single-page Next.js (App Router) app that lets the user pick a document type, upload an image, and view the extracted fields in a readable table. For ad-hoc documents, the user can pick **Other** and build a schema in the UI (no raw JSON).

## API contract

Two backend endpoints are used depending on the selected document type:

### 1. Predefined types → `/extract-by-type`

```
POST http://<host>:8001/api/v1/ocr/extract-by-type
Content-Type: multipart/form-data

  file:          <image file>           (JPEG / PNG / WEBP)
  document_type: "nid" | "edu_certificate"
```

### 2. Custom schema (the "Other" option) → `/extract`

```
POST http://<host>:8001/api/v1/ocr/extract
Content-Type: multipart/form-data

  file:       <image file>
  schema_str: <stringified JSON schema>
```

The `schema_str` value must be a JSON object of this shape (max 30 properties, no nesting):

```json
{
  "type": "object",
  "properties": {
    "<field_name>": { "type": "string", "description": "<optional hint>" }
  }
}
```

Allowed `type` values: `string`, `number`, `integer`, `boolean`, `null`. The UI builds this object from the user's field rows — the user never writes JSON.

Response (200):

```json
{
  "data": {
    "name_en": "...",
    "name_bn": "...",
    "...": "..."
  },
  "metadata": {
    "preprocess_time_ms": 12.3,
    "llm_time_ms": 1456.7,
    "total_time_ms": 1480.1,
    "model": "gemma4:e4b",
    "llm_base_url": "http://localhost:11434/v1",
    "prompt_tokens": 1234,
    "completion_tokens": 56,
    "filename": "card.jpg",
    "image_size_bytes": 87654,
    "image_dimensions": "1024x768",
    "document_type": "nid"
  }
}
```

Errors come back as HTTP 4xx/5xx with a JSON body. `data` keys vary by document type — render them generically.

## Document types

The dropdown shows the two backend-defined types plus a special **Other** entry that switches the form into custom-schema mode:

| value             | label                  | endpoint            |
|-------------------|------------------------|---------------------|
| `nid`             | NID (National ID)      | `/extract-by-type`  |
| `edu_certificate` | Education Certificate  | `/extract-by-type`  |
| `other`           | Other (custom fields)  | `/extract`          |

When the backend adds more predefined types, update this table.

## Project setup

```bash
npx create-next-app@latest ocr-ui --ts --app --eslint --tailwind --src-dir --import-alias "@/*"
cd ocr-ui
```

Set the backend URL in `.env.local`:

```
OCR_API_BASE=http://localhost:8001
```

## CORS — use a server proxy

The FastAPI service has no CORS middleware, so the browser cannot call it directly. Forward through a Next.js route handler instead. This also keeps `OCR_API_BASE` server-side.

Create one shared helper and two thin route handlers — one per upstream endpoint.

`src/app/api/_proxy.ts`:

```ts
import { NextRequest, NextResponse } from "next/server";

export async function proxy(req: NextRequest, upstreamPath: string) {
  const incoming = await req.formData();
  const upstream = await fetch(`${process.env.OCR_API_BASE}${upstreamPath}`, {
    method: "POST",
    body: incoming,
  });
  const body = await upstream.text();
  return new NextResponse(body, {
    status: upstream.status,
    headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
  });
}
```

`src/app/api/extract-by-type/route.ts`:

```ts
import { NextRequest } from "next/server";
import { proxy } from "../_proxy";
export const runtime = "nodejs";
export const POST = (req: NextRequest) => proxy(req, "/api/v1/ocr/extract-by-type");
```

`src/app/api/extract/route.ts`:

```ts
import { NextRequest } from "next/server";
import { proxy } from "../_proxy";
export const runtime = "nodejs";
export const POST = (req: NextRequest) => proxy(req, "/api/v1/ocr/extract");
```

The browser POSTs to `/api/extract-by-type` or `/api/extract`; the route handler relays the multipart body unchanged.

## The single page

Replace `src/app/page.tsx` with a client component. State:

- `documentType` — `"nid" | "edu_certificate" | "other"`
- `file` — the uploaded image
- `customFields` — list of `{ name, type, description }` rows (only used when `documentType === "other"`)
- `result` / `error` / `loading`

Behavior:

- For predefined types, post `file` + `document_type` to `/api/extract-by-type`.
- For `other`, build a JSON schema from `customFields`, stringify it, and post `file` + `schema_str` to `/api/extract`.

```tsx
"use client";

import { useState } from "react";

const DOC_TYPES = [
  { value: "nid", label: "NID (National ID)" },
  { value: "edu_certificate", label: "Education Certificate" },
  { value: "other", label: "Other (custom fields)" },
] as const;

const FIELD_TYPES = ["string", "number", "integer", "boolean", "null"] as const;
type FieldType = typeof FIELD_TYPES[number];

type CustomField = { name: string; type: FieldType; description: string };

type ExtractResponse = {
  data: Record<string, unknown>;
  metadata: Record<string, string | number>;
};

const emptyField = (): CustomField => ({ name: "", type: "string", description: "" });

function buildSchema(fields: CustomField[]): object {
  const properties: Record<string, { type: FieldType; description?: string }> = {};
  for (const f of fields) {
    const name = f.name.trim();
    if (!name) continue;
    const prop: { type: FieldType; description?: string } = { type: f.type };
    const desc = f.description.trim();
    if (desc) prop.description = desc;
    properties[name] = prop;
  }
  return { type: "object", properties };
}

export default function Page() {
  const [documentType, setDocumentType] = useState<string>(DOC_TYPES[0].value);
  const [file, setFile] = useState<File | null>(null);
  const [customFields, setCustomFields] = useState<CustomField[]>([emptyField()]);
  const [result, setResult] = useState<ExtractResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const isOther = documentType === "other";

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const fd = new FormData();
      fd.append("file", file);

      let endpoint: string;
      if (isOther) {
        const schema = buildSchema(customFields);
        const propCount = Object.keys((schema as { properties: object }).properties).length;
        if (propCount === 0) throw new Error("Add at least one field with a name.");
        fd.append("schema_str", JSON.stringify(schema));
        endpoint = "/api/extract";
      } else {
        fd.append("document_type", documentType);
        endpoint = "/api/extract-by-type";
      }

      const res = await fetch(endpoint, { method: "POST", body: fd });
      const json = await res.json();
      if (!res.ok) throw new Error(json?.detail?.message ?? json?.error?.message ?? `HTTP ${res.status}`);
      setResult(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-3xl p-6 space-y-6">
      <h1 className="text-2xl font-semibold">Document OCR</h1>

      <form onSubmit={onSubmit} className="space-y-4 rounded-lg border p-4">
        <label className="block">
          <span className="block text-sm font-medium">Document type</span>
          <select
            value={documentType}
            onChange={(e) => setDocumentType(e.target.value)}
            className="mt-1 block w-full rounded border p-2"
          >
            {DOC_TYPES.map((t) => (
              <option key={t.value} value={t.value}>{t.label}</option>
            ))}
          </select>
        </label>

        {isOther && (
          <SchemaBuilder fields={customFields} onChange={setCustomFields} />
        )}

        <label className="block">
          <span className="block text-sm font-medium">Image</span>
          <input
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="mt-1 block w-full"
          />
        </label>

        <button
          type="submit"
          disabled={!file || loading}
          className="rounded bg-black px-4 py-2 text-white disabled:opacity-50"
        >
          {loading ? "Extracting…" : "Extract"}
        </button>
      </form>

      {error && (
        <div className="rounded border border-red-300 bg-red-50 p-3 text-red-800">{error}</div>
      )}

      {result && <ResultView result={result} />}
    </main>
  );
}

function SchemaBuilder({
  fields,
  onChange,
}: {
  fields: CustomField[];
  onChange: (next: CustomField[]) => void;
}) {
  function update(i: number, patch: Partial<CustomField>) {
    onChange(fields.map((f, idx) => (idx === i ? { ...f, ...patch } : f)));
  }
  function remove(i: number) {
    onChange(fields.filter((_, idx) => idx !== i));
  }
  function add() {
    onChange([...fields, emptyField()]);
  }

  return (
    <div className="rounded border bg-gray-50 p-3 space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium">Custom fields</span>
        <button
          type="button"
          onClick={add}
          className="rounded border bg-white px-2 py-1 text-xs"
        >
          + Add field
        </button>
      </div>

      {fields.length === 0 && (
        <p className="text-xs text-gray-500">No fields yet — add at least one.</p>
      )}

      {fields.map((f, i) => (
        <div key={i} className="grid grid-cols-12 gap-2">
          <input
            placeholder="field_name"
            value={f.name}
            onChange={(e) => update(i, { name: e.target.value })}
            className="col-span-4 rounded border p-1 text-sm"
          />
          <select
            value={f.type}
            onChange={(e) => update(i, { type: e.target.value as FieldType })}
            className="col-span-2 rounded border p-1 text-sm"
          >
            {FIELD_TYPES.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
          <input
            placeholder="description (optional)"
            value={f.description}
            onChange={(e) => update(i, { description: e.target.value })}
            className="col-span-5 rounded border p-1 text-sm"
          />
          <button
            type="button"
            onClick={() => remove(i)}
            className="col-span-1 rounded border bg-white text-sm"
            aria-label="Remove field"
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}

function ResultView({ result }: { result: ExtractResponse }) {
  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold">Extracted fields</h2>
        <FieldsTable fields={result.data} />
      </div>
      <details className="rounded border p-3 text-sm">
        <summary className="cursor-pointer font-medium">Metadata</summary>
        <FieldsTable fields={result.metadata as Record<string, string>} />
      </details>
    </section>
  );
}

function FieldsTable({ fields }: { fields: Record<string, string | number> }) {
  const entries = Object.entries(fields);
  if (entries.length === 0) return <p className="text-sm text-gray-500">No fields returned.</p>;
  return (
    <table className="mt-2 w-full border-collapse text-sm">
      <tbody>
        {entries.map(([k, v]) => (
          <tr key={k} className="border-b">
            <th className="w-1/3 py-1 pr-3 text-left align-top font-medium text-gray-600">{k}</th>
            <td className="py-1 break-words">{v === "" ? <span className="text-gray-400">—</span> : String(v)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
```

`FieldsTable` is schema-agnostic — it walks whatever keys the backend returns, so it adapts to new document types automatically.

## Run

In one terminal, the backend:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

In another, the Next.js app:

```bash
npm run dev   # http://localhost:3000
```

## Manual test checklist

- Page loads with the dropdown defaulting to `nid`.
- Upload an NID image → table shows `name_en`, `name_bn`, `father`, `mother`, `dob`, `nid_number`.
- Switch to `edu_certificate`, upload a certificate image → table shows all 18 fields; empty fields render as `—`.
- Switch to **Other** → schema-builder appears with one empty row. Add fields (e.g. `invoice_no` / string, `total` / number, `vendor` / string with description "Seller name"), upload an image → result table shows exactly those keys.
- Submitting **Other** with no named fields → red error banner ("Add at least one field with a name.") and no network call.
- Upload a non-image / oversized file → red error banner with the backend's message.
- Backend offline → error banner shows the network/HTTP error.
