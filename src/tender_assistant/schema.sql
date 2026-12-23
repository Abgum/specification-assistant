CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    spec_key              text NOT NULL,          -- same specification, any version
    title                 text NOT NULL,
    version_date          date NOT NULL,
    filename              text NOT NULL,
    sha256                text NOT NULL UNIQUE,
    page_count            integer,
    pages_are_approximate boolean NOT NULL,
    embedding_model       text NOT NULL,
    created_at            timestamptz NOT NULL DEFAULT now(),
    UNIQUE (spec_key, version_date)
);

CREATE TABLE IF NOT EXISTS clauses (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    article     integer NOT NULL,
    paragraph   integer NOT NULL,
    title       text NOT NULL,
    page        integer,
    body        text NOT NULL,
    UNIQUE (document_id, article, paragraph)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    number      text NOT NULL,                    -- 12.4 or 12.4.a
    title       text NOT NULL,
    page        integer,
    body        text NOT NULL,
    search_text text NOT NULL,                    -- Turkish lower case, no amendment notes
    embedding   vector(1024) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('turkish', search_text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS traces (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    question      text NOT NULL,
    spec_key      text NOT NULL,
    version_date  date NOT NULL,
    search_mode   text NOT NULL,
    retrieved     jsonb NOT NULL,                 -- chunks, ranks and scores as given to the model
    model         text NOT NULL,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    cost_usd      numeric(12, 6),                 -- NULL when the model has no price in config.toml
    duration_ms   integer NOT NULL,
    outcome       text NOT NULL,                  -- answered | not_found | rejected | error
    answer        text NOT NULL,
    source_ids    bigint[] NOT NULL,              -- chunk ids returned by the model, unfiltered
    detail        text                            -- why it was rejected or failed
);

CREATE TABLE IF NOT EXISTS change_explanations (
    old_text_hash text NOT NULL,
    new_text_hash text NOT NULL,
    model         text NOT NULL,
    explanation   text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (old_text_hash, new_text_hash, model)
);
