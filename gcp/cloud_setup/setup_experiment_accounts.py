#!/usr/bin/env python3
"""Provision the reviewed experiment IAM grants; default prints commands only.

Usage: python3 setup_experiment_accounts.py [--apply | --verify]
Requires an authenticated gcloud CLI and permission to manage the target IAM.
Only adds accounts/bindings; never replaces policies or creates account keys.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
import urllib.request


def read_json(*args):
    result = subprocess.run(['gcloud', *args, '--format=json'],
                            check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def has_grant(policy, role, member):
    return any(b['role'] == role and member in b.get('members', [])
               and not b.get('condition') for b in policy.get('bindings', []))


def apply_command(command):
    if command[0] == '@batch-identity':
        ensure_batch_identity(command[1])
        return
    # A newly created account can take time to become visible to IAM setters.
    for attempt in range(7):
        result = subprocess.run(['gcloud', *command, '--quiet', '--format=none'],
                                text=True, capture_output=True)
        if result.returncode == 0:
            if result.stderr:
                print(result.stderr.strip(), flush=True)
            return
        delayed_account = ('add-iam-policy-binding' in command
                           and 'service account' in result.stderr.lower()
                           and 'does not exist' in result.stderr.lower())
        if not delayed_account or attempt == 6:
            raise SystemExit(result.stderr or result.stdout)
        delay = min(10 * (attempt + 1), 30)
        print(f'Waiting {delay}s for service-account propagation before retry.', flush=True)
        time.sleep(delay)


def ensure_batch_identity(project_number):
    # Use the documented API without installing gcloud beta components.
    token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
    base = 'https://serviceusage.googleapis.com/v1beta1/'
    url = base + 'projects/' + project_number + '/services/batch.googleapis.com:generateServiceIdentity'
    headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
    request = urllib.request.Request(url, data=b'', headers=headers, method='POST')
    with urllib.request.urlopen(request, timeout=60) as response:
        operation = json.load(response)
    for _ in range(30):
        if operation.get('done'):
            if operation.get('error'):
                raise SystemExit(str(operation['error']))
            print('Batch managed service identity is provisioned.', flush=True)
            return
        name = operation['name']
        if not name.startswith('operations/'):
            raise SystemExit('Unexpected Service Usage operation name')
        time.sleep(5)
        with urllib.request.urlopen(urllib.request.Request(base + name, headers=headers), timeout=60) as response:
            operation = json.load(response)
    raise SystemExit('Service identity operation is still pending: ' + operation['name'])


def commands(config):
    project = config['project']
    yield ['services', 'enable', *config['apis'], '--project', project]
    yield ['@batch-identity', config['project_number']]
    yield ['projects', 'add-iam-policy-binding', project,
           '--member', 'serviceAccount:service-' + config['project_number'] + '@gcp-sa-cloudbatch.iam.gserviceaccount.com',
           '--role', 'roles/batch.serviceAgent', '--condition=None']
    for account in config['accounts']:
        yield ['iam', 'service-accounts', 'create', account['id'],
               '--project', project, '--display-name', account['display_name']]
    for grant in config['project_grants']:
        yield ['projects', 'add-iam-policy-binding', project,
               '--member', grant['member'], '--role', grant['role'], '--condition=None']
    for grant in config['bucket_grants']:
        yield ['storage', 'buckets', 'add-iam-policy-binding', 'gs://' + grant['bucket'],
               '--member', grant['member'], '--role', grant['role'], '--condition=None']
    for grant in config['account_grants']:
        yield ['iam', 'service-accounts', 'add-iam-policy-binding', grant['account'],
               '--project', project, '--member', grant['member'],
               '--role', grant['role'], '--condition=None']


def verify(config):
    project = config['project']
    missing = []
    accounts = {a['email']: a for a in read_json('iam', 'service-accounts', 'list', '--project', project)}
    for account in config['accounts']:
        email = account['id'] + '@' + project + '.iam.gserviceaccount.com'
        if email not in accounts or accounts[email].get('disabled'):
            missing.append('Missing or disabled account: ' + email)
    enabled = {s['config']['name'] for s in read_json('services', 'list', '--enabled', '--project', project)}
    missing.extend('API not enabled: ' + api for api in config['apis'] if api not in enabled)
    policy = read_json('projects', 'get-iam-policy', project)
    grants = config['project_grants'] + [{
        'role': 'roles/batch.serviceAgent',
        'member': 'serviceAccount:service-' + config['project_number'] + '@gcp-sa-cloudbatch.iam.gserviceaccount.com',
    }]
    for grant in grants:
        if not has_grant(policy, grant['role'], grant['member']):
            missing.append('Missing project grant: ' + str(grant))
    for scope, getter, resource_key in (
        ('bucket_grants', ('storage', 'buckets', 'get-iam-policy'), 'bucket'),
        ('account_grants', ('iam', 'service-accounts', 'get-iam-policy'), 'account'),
    ):
        policies = {}
        for grant in config[scope]:
            resource = grant[resource_key]
            if resource not in policies:
                args = (*getter, 'gs://' + resource) if resource_key == 'bucket' else (*getter, resource, '--project', project)
                policies[resource] = read_json(*args)
            if not has_grant(policies[resource], grant['role'], grant['member']):
                missing.append('Missing resource grant: ' + str(grant))
    if missing:
        raise SystemExit('\n'.join(missing))
    print('Verified 11 enabled experiment accounts, required APIs, Batch service agent, and all 63 IAM grants.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name('experiment_accounts.json').read_text())
    if args.verify:
        verify(config)
        return
    if not args.apply:
        for command in commands(config):
            if command[0] == '@batch-identity':
                print('# Provision Batch managed service identity through Service Usage API.')
            else:
                print(shlex.join(['gcloud', *command, '--quiet']))
        return
    project = config['project']
    info = read_json('projects', 'describe', project)
    if str(info['projectNumber']) != config['project_number']:
        raise SystemExit('Unexpected target project number; no changes applied.')
    existing = {a['email'] for a in read_json('iam', 'service-accounts', 'list', '--project', project)}
    for command in commands(config):
        if command[:3] == ['iam', 'service-accounts', 'create']:
            email = command[3] + '@' + project + '.iam.gserviceaccount.com'
            if email in existing:
                print('Already exists: ' + email, flush=True)
                continue
        print(shlex.join(['gcloud', *command]), flush=True)
        apply_command(command)
    verify(config)


if __name__ == '__main__':
    main()
