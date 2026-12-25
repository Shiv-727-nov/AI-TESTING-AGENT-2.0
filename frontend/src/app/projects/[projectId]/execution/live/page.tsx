"use client";

import React from 'react';
import { useParams } from 'next/navigation';
import LivePlaywrightViewer from '../../../../../components/execution/LivePlaywrightViewer';

export default function LivePlaywrightPage() {
  const { projectId } = useParams() as { projectId: string };
  return <LivePlaywrightViewer projectId={projectId} />;
}
