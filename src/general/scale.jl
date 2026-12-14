import Distributions: scale!

"""

# scale_df_cols!

Augment a DataFrame with scaled values of 1 or more columns.
`scale!(df, vars, ext)` is the same function under its StatisticalRethinking name.

### Method
```julia
scale_df_cols!(df, var, ext)
```

### Required arguments
```julia
* `df::DataFrame`                      : DataFrame
* `var::Union{Symbol, Vector{Symbol}}` : Variables to scale
* `ext::String="_s"`                   : Suffix for scaled variable(s)
```

### Return values
```julia
* `result::DataFrame`                  : Augmented DataFrame
```

### Example
```julia
scale_df_cols!(df, :var1)

or

scale_df_cols!(mydf, [:var1, var2])
```

"""
function scale_df_cols!(
    df::DataFrame, 
    vars::Vector{Symbol}, 
    ext="_s")

    for var in vars
        mean_var = mean(df[!, var])
        std_var = std(df[!, var])

        df[!, Symbol("$(String(var))$ext")] = 
            (df[:, var] .- mean_var)/std_var
    end
    df
end

function scale_df_cols!(
    df::DataFrame, 
    var::Symbol, 
    ext="_s")

    mean_var = mean(df[!, var])
    std_var = std(df[!, var])

    df[!, Symbol("$(String(var))$ext")] = 
        (df[:, var] .- mean_var)/std_var

end

scale!(df::DataFrame, vars::Vector{Symbol}, ext="_s") = scale_df_cols!(df, vars, ext)
scale!(df::DataFrame, var::Symbol, ext="_s") = scale_df_cols!(df, var, ext)

export
    scale_df_cols!,
    scale!
