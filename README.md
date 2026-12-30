# NBA props analytics

Train + run everything: python pipeline.py   (needs ODDS_API_KEY environment variable)
Test without a key: not possible; pipeline calls The Odds API for lines and props.
Outputs: outputs/props_latest.(csv|json|md), outputs/history/, outputs/results*.{csv,json}
Automation: .github/workflows/daily.yml (add ODDS_API_KEY as a repository secret)
