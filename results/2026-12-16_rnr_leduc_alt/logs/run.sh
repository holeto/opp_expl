cd scripts; O=$1; export JAX_PLATFORMS=cpu
B="nash nash:0.1 nash:0.3 nash:0.5 cfr:3 cfr:5 cfr:10 cfr:20 cfr:50 cfr:200"; C="nash nash:0.3 cfr:5 cfr:10 cfr:50"
run() { n=$1; shift; echo "start $n $(date '+%F %T')"; uv run --no-sync python rnr_leduc_alt.py "$@" > $O/$n.txt 2>&1; echo "end $n exit $? $(date '+%F %T')"; }
md5sum rnr_leduc_alt.py ../src/oppex/cfr/rnr_range_cfr.py; git rev-parse HEAD; git status --short ../src .
for e in "" --every; do s=${e:+_every}
run main$s --blueprints $B --alt bp prev prev_tight min --p 0 0.2 0.5 $e
run noise0.4$s --blueprints $B --alt bp prev min --p 0 0.2 --noise 0.4 --seeds 5 $e
run noise1.1$s --blueprints $B --alt bp prev min --p 0 0.2 --noise 1.1 --seeds 5 $e
done
run iters5000 --blueprints $C --alt bp prev prev_tight min --iters 5000
run depth2 --blueprints $C --alt bp prev min --depth 2
echo ALLDONE
