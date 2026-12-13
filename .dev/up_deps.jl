# A simple script for updating the manifest in all environments.

using Pkg: Pkg
using REPL: REPL

function update_deps(root = pwd(); pkg = nothing, precompile::Bool = false, auto_all::Bool = false)
    root = abspath(root)
    projects = String[]

    for (dir, _, _) in walkdir(root)
        project = Pkg.Types.projectfile_path(dir; strict = true)
        isnothing(project) || push!(projects, project)
    end

    isempty(projects) && return nothing

    if !auto_all
        menu = REPL.TerminalMenus.MultiSelectMenu(relpath.(projects, root); charset = :ascii)
        selected = REPL.TerminalMenus.request("Select environments to update:", menu)
        projects = projects[sort!(collect(selected))]
        isempty(projects) && return nothing
    end

    precompile_setting = precompile ? get(ENV, "JULIA_PKG_PRECOMPILE_AUTO", nothing) : "0"

    withenv("JULIA_PKG_PRECOMPILE_AUTO" => precompile_setting) do

        # Update each workspace or independent environment.
        @static if VERSION >= v"1.12"
            if isnothing(pkg)
                projects = unique(Pkg.Types.find_root_base_project.(projects))
            end
        end

        for project in projects
            @info "Updating environment" project

            Pkg.activate(project) do
                if !isnothing(pkg)
                    Pkg.update(pkg)
                else
                    @static if VERSION >= v"1.12"
                        Pkg.update(; workspace = true)
                    else
                        Pkg.update()
                    end
                end
            end
        end
    end

    return nothing
end

root = dirname(@__DIR__)
update_deps(root; auto_all = true)
