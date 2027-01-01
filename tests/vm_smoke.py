"""Real VM: create, run, save (no process left), restore (memory continues), vault copy, destroy. Needs docker, /dev/kvm, a base."""
import os, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import vm as V

owner, name = "smoke-" + "a-rather-long-user-id-" * 3, "t1"
v = V.VM(owner, name)
v.destroy()
t = time.time()
code, out = v.run("id -un; uname -r; sudo -n id -u; cat /proc/sys/kernel/random/boot_id")
print(f"create+boot+run {time.time() - t:.1f}s", code, out.split())
assert code == 0 and out.split()[0] == "agent" and out.split()[2] == "0"
boot = out.split()[-1]
# a process that only lives in memory: it counts up in a tmpfs
v.run("nohup sh -c 'i=0; while :; do i=$((i+1)); echo $i > /dev/shm/count; sleep 0.2; done' >/dev/null 2>&1 &")
time.sleep(2)
before = int(v.run("cat /dev/shm/count")[1])
t = time.time()
v.save()
print(f"save {time.time() - t:.1f}s, state {os.path.getsize(v.dir + '/state') >> 20} MB")
assert v.state() == "saved" and not V._docker("ps", "-aq", "--filter", f"name=^{v.container}$").stdout.strip()
time.sleep(5)
t = time.time()
code, out = v.run("cat /dev/shm/count; cat /proc/sys/kernel/random/boot_id; date +%s")
count, boot2, now = out.split()
print(f"restore+run {time.time() - t:.1f}s count {before} -> {count}, clock off by {abs(int(now) - time.time()):.0f}s")
assert boot2 == boot and int(count) > before and not os.path.exists(v.dir + "/state") and abs(int(now) - time.time()) < 5
time.sleep(1)
assert int(v.run("cat /dev/shm/count")[1]) > int(count)
with tempfile.NamedTemporaryFile("w", delete=False) as f:
    f.write("dummy-value-for-test\n")
V.vault_add(owner, f.name, ".config/demo/token")
os.unlink(f.name)
assert v.share_credentials() == [".config/demo/token"]
assert v.run("cat .config/demo/token; stat -c %a .config/demo/token")[1].split() == ["dummy-value-for-test", "600"]
assert "dummy-value" not in open(V.HOME + "/audit.jsonl").read()
print("network:", v.run("curl -sS -m20 -o /dev/null -w '%{http_code}' https://cloud-images.ubuntu.com/ ; echo; curl -s -m5 -o /dev/null -w '%{http_code}' http://10.0.2.2:8400/v1/models")[1].split())
assert v.run("exit 3")[0] == 3 and v.run("sleep 30", timeout=2)[0] == 124
v.destroy()
assert v.state() == "absent"
import shutil; shutil.rmtree(V.HOME + "/creds/" + owner)
print("VM SMOKE PASSED")
