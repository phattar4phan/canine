{
  description = "canine";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
  let 
    system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.${system};
    python = pkgs.python312;
  in 
  {
    devShells.${system}.default = pkgs.mkShell {
      packages = [
        python
        pkgs.uv
      ];

      shellHook = ''
        export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc pkgs.zlib ]}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib

        export UV_PYTHON=${python}/bin/python3
        export UV_NO_MANAGED_PYTHON=1

        if [ ! -x env/bin/python ]; then
          uv venv env --python ${python}/bin/python3
        fi

        export UV_PROJECT_ENVIRONMENT=env
        source env/bin/activate

        case $- in
          *i*)
            if [ "$(basename ''${SHELL:-})" = fish ]; then
              deactivate
              exec fish -C 'source env/bin/activate.fish'
            fi
            ;;
        esac
        fish
      '';
    };
  };
}