# QuickViz

Quick matplotlib visualizations for exploring ML data.

Pass a pandas DataFrame and get a fast first look at it: distributions,
missing values, relationships, a target, and data over time. Every plot works
with sensible defaults, and every default can be overridden, so the same call
that gives a quick look can also produce a figure ready to publish.

QuickViz uses only matplotlib, numpy and pandas.

## Installation

```bash
pip install git+https://github.com/jagraves21/quickviz.git
```

Requires Python 3.10 or later.

## Example

```python
import quickviz as qv

qv.overview(df, target="Defaulted")
```

## Examples

The [`examples/`](examples) folder has four notebooks, each an exploratory
analysis of a dataset:

- **Tabular-Data-Simple** and **Tabular-Data-Advanced**: loan applications.
- **Time-Series-Simple** and **Time-Series-Advanced**: hourly household
  electricity use.

The *Simple* notebooks use default settings; the *Advanced* ones show the
options.

## License

QuickViz is distributed under the [MIT License](LICENSE).

