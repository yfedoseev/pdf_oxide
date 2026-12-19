# Credo with its default check set: `strict: true` reports everything, and the
# checks are not restricted, so `mix credo --strict` in CI lints the code.
%{
  configs: [
    %{
      name: "default",
      files: %{included: ["lib/", "test/"], excluded: []},
      strict: true
    }
  ]
}
