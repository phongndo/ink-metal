{
  description = "Metal inference engine for Inkling 2 Mini on Apple Silicon";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.aarch64-darwin;
    in
    {
      devShells.aarch64-darwin.default = pkgs.mkShell {
        packages = [
          pkgs.uv # ruff and ty come from uv.lock
          pkgs.clang-tools # clangd, clang-format, clang-tidy
          pkgs.nixfmt
          pkgs.statix
          pkgs.deadnix
          pkgs.nixd
          pkgs.macmon
          pkgs.smartmontools
        ];
      };
      formatter.aarch64-darwin = pkgs.nixfmt-tree;
    };
}
