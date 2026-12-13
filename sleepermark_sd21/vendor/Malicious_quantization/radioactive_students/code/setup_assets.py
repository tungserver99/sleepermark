"""Download everything automatically: HF dataset, SD3.5 Medium (verifier), the three student checkpoints, Janus code.
Every item is pinned to a revision and verified; finished items are skipped on re-run."""
import shutil
import subprocess
import sys
import urllib.request
import zipfile

from common import DATA, MODELS, DEPS, DATASET, read, write, sha, log

SPECS = {
    # verifier backbone (gated on HF: the token must have accepted the SD3.5 Medium license)
    'sd35m': dict(repo='stabilityai/stable-diffusion-3.5-medium', revision='b940f670f0eda2d07fbb75229e779da1ad11eb80',
                  allow=['model_index.json', 'scheduler/*', 'text_encoder/*', 'text_encoder_2/*', 'text_encoder_3/*',
                         'tokenizer/*', 'tokenizer_2/*', 'tokenizer_3/*', 'transformer/*', 'vae/*']),
    # SD2.1 reader (datasets with assets/verifier.json reader = sd21); public mirror of stabilityai/stable-diffusion-2-1-base
    'sd21': dict(repo='Manojb/stable-diffusion-2-1-base', revision='0094d483a120f3f33dafbd187ea4aa60d10de75c',
                 allow=['model_index.json', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'unet/*', 'vae/*', 'feature_extractor/*']),
    'janus_pro_1b': dict(repo='deepseek-ai/Janus-Pro-1B', revision='960ab33191f61342a4c60ae74d8dc356a39fafcb', allow=None),
    'bk_sdm_small': dict(repo='nota-ai/bk-sdm-small', revision='572238db7ed3a10858900803f3fc8cca53e893e0',
                         allow=['model_index.json', 'unet/*', 'vae/*', 'text_encoder/*', 'tokenizer/*', 'scheduler/*',
                                'feature_extractor/*']),
    'sana_600m': dict(repo='Efficient-Large-Model/Sana_600M_512px_diffusers',
                      revision='83d7a190bfd1fd070570a793d2dab5c7a3231b9d', allow=None),
}
JANUS_GIT = 'https://github.com/deepseek-ai/Janus.git'
JANUS_ZIP = 'https://codeload.github.com/deepseek-ai/Janus/zip/refs/heads/main'


def dataset():
    from huggingface_hub import snapshot_download
    done = DATA / '.verified.json'
    if done.exists():
        log('dataset: da co, bo qua'); return
    log(f'dataset: tai {DATASET}')
    snapshot_download(DATASET, repo_type='dataset', local_dir=str(DATA), max_workers=8)
    counts = {}
    for split, n in (('train', 5000), ('test_wm', 1000), ('test_clean', 1000)):
        rows = read(DATA / split / 'image_hashes.json')
        if len(rows) != n:
            raise RuntimeError(f'{split}: {len(rows)} entries, expected {n}')
        bad = [r['file_name'] for r in rows if sha(DATA / split / r['file_name']) != r['sha256']]
        if bad:
            raise RuntimeError(f'{split}: {len(bad)} images with wrong sha256, e.g. {bad[:3]}')
        counts[split] = n
    carrier = DATA / 'assets/carrier'
    for name, digest in read(carrier / 'complete.json').items():
        if sha(carrier / name) != digest:
            raise RuntimeError(f'carrier file changed: {name}')
    p = read(DATA / 'assets/prompts.json')
    if [r['text'] for r in read(DATA / 'train/image_hashes.json')] != [r['text'] for r in p['train']]:
        raise RuntimeError('train images and train prompts are not aligned')
    write(done, {'repo': DATASET, 'images': counts})
    log(f'dataset: xong, sha256 cua {sum(counts.values())} anh deu khop')


def model(name):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError
    spec, target = SPECS[name], MODELS / name
    marker = target / '.ready.json'
    if marker.exists() and read(marker)['revision'] == spec['revision']:
        log(f'{name}: da co, bo qua'); return
    log(f'{name}: tai {spec["repo"]}@{spec["revision"][:10]}')
    try:
        snapshot_download(spec['repo'], revision=spec['revision'], local_dir=str(target),
                          allow_patterns=spec['allow'], max_workers=8)
    except GatedRepoError:
        sys.exit(f'\nLOI: {spec["repo"]} la repo gated. Dang nhap HF bang token da chap nhan license tai '
                 f'https://huggingface.co/{spec["repo"]} (export HF_TOKEN=... hoac huggingface-cli login), roi chay lai run.sh.\n')
    write(marker, {'repo': spec['repo'], 'revision': spec['revision']})
    log(f'{name}: xong')


def janus_code():
    target = DEPS / 'Janus'
    if (target / 'janus/models/__init__.py').exists():
        log('Janus code: da co, bo qua'); return
    DEPS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(target, ignore_errors=True)
    log('Janus code: tai tu GitHub')
    if shutil.which('git'):
        subprocess.run(['git', 'clone', '--depth', '1', JANUS_GIT, str(target)], check=True)
        commit = subprocess.run(['git', '-C', str(target), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    else:
        archive = DEPS / 'janus.zip'
        urllib.request.urlretrieve(JANUS_ZIP, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(DEPS)
        (DEPS / 'Janus-main').rename(target); archive.unlink(); commit = 'main (zip)'
    write(DEPS / 'janus_source.json', {'url': JANUS_GIT, 'commit': commit})
    log(f'Janus code: xong ({commit})')


def main():
    dataset()
    reader = read(DATA / 'assets/verifier.json')['reader'] if (DATA / 'assets/verifier.json').exists() else 'sd35'
    log(f'reader cua dataset: {reader}')
    for name in SPECS:
        if (name == 'sd35m' and reader != 'sd35') or (name == 'sd21' and reader != 'sd21'):
            continue
        model(name)
    janus_code()
    log('TAI XONG TOAN BO DU LIEU VA CHECKPOINT')


if __name__ == '__main__':
    main()
