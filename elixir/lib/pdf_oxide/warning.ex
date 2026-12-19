defmodule PdfOxide.Warning do
  @moduledoc """
  One structured diagnostic raised while a document was parsed.

  The NIF hands warnings across as a JSON array because JSON is the right *wire*
  format — it is the frozen contract, and fields can be added without touching a
  NIF signature. It is the wrong API format, so the parse happens here rather
  than in every application.

  ## `category` is a string, never an atom

  The Rust `WarningCategory` it mirrors is `#[non_exhaustive]` and gains variants
  in minor releases. Two things follow, and both are deliberate:

    * it is **not** an atom — `String.to_atom/1` on a token from a future release
      would leak entries into the atom table, which is not garbage collected, and
      `String.to_existing_atom/1` would raise instead;
    * it is **not** matched exhaustively — compare against `categories/0` when
      you recognise a token, and pass anything else through.
  """

  @typedoc "The snake_case category token. An OPEN set."
  @type category :: String.t()

  @typedoc """
  A structured diagnostic.

  `page` is `nil` for a document-scoped warning (xref recovery, trailer parse);
  `nil` and `0` are different answers.
  """
  @type t :: %__MODULE__{
          category: category(),
          page: non_neg_integer() | nil,
          message: String.t(),
          spec_section: String.t() | nil
        }

  defstruct category: "", page: nil, message: "", spec_section: nil

  @categories ~w(
    spec_violation
    to_unicode_missing
    xref_recovery
    operator_cap_exceeded
    type3_font
    eof_premature
    encryption
    font
  )

  @doc """
  The category tokens known when this binding was generated.

  The set is **open**: treat an unlisted token as valid and pass it through.
  """
  @spec categories() :: [category()]
  def categories, do: @categories

  @doc """
  True when the warning belongs to the document rather than to a page.
  """
  @spec document_scoped?(t()) :: boolean()
  def document_scoped?(%__MODULE__{page: nil}), do: true
  def document_scoped?(%__MODULE__{}), do: false

  @doc """
  Parse the NIF's JSON array into structs.

  Every "nothing to report" payload yields `{:ok, []}` rather than an error: a
  clean document is the common case, and a caller who learns to ignore the error
  tuple stops noticing the real ones.

  Returns `{:error, reason}` on a malformed payload or a non-array.
  """
  @spec parse(binary() | nil) :: {:ok, [t()]} | {:error, term()}
  def parse(raw) when raw in [nil, "", "[]", "null"], do: {:ok, []}

  def parse(raw) when is_binary(raw) do
    case Jason.decode(raw) do
      {:ok, entries} when is_list(entries) -> {:ok, Enum.map(entries, &from_map/1)}
      {:ok, _other} -> {:error, :expected_json_array}
      {:error, reason} -> {:error, reason}
    end
  end

  @doc """
  As `parse/1`, but raises on a malformed payload.
  """
  @spec parse!(binary() | nil) :: [t()]
  def parse!(raw) do
    case parse(raw) do
      {:ok, warnings} -> warnings
      {:error, reason} -> raise ArgumentError, "structured warnings: #{inspect(reason)}"
    end
  end

  defp from_map(entry) when is_map(entry) do
    %__MODULE__{
      category: string_or(entry["category"], ""),
      page: integer_or_nil(entry["page"]),
      message: string_or(entry["message"], ""),
      spec_section: string_or(entry["spec_section"], nil)
    }
  end

  defp from_map(_), do: %__MODULE__{}

  defp string_or(v, _default) when is_binary(v), do: v
  defp string_or(_, default), do: default

  defp integer_or_nil(v) when is_integer(v), do: v
  defp integer_or_nil(_), do: nil
end

defimpl String.Chars, for: PdfOxide.Warning do
  def to_string(%PdfOxide.Warning{page: nil, category: c, message: m}), do: "[#{c}] #{m}"
  def to_string(%PdfOxide.Warning{page: p, category: c, message: m}), do: "[#{c}] p#{p}: #{m}"
end
