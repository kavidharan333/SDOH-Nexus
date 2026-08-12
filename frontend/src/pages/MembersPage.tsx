import React from 'react';
import { PageContainer } from '../components/layout/PageContainer';
import { PageHeader } from '../components/layout/PageHeader';
import { MemberFilters } from '../components/members/MemberFilters';
import { MemberTable } from '../components/members/MemberTable';
import { useMembers } from '../hooks/useMembers';
import { SkeletonTableRow } from '../components/common/Skeleton';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import { Button } from '../components/common/Button';
import { Download } from 'lucide-react';
import { exportToCSV, membersToCSVData } from '../utils/csv';

export const MembersPage: React.FC = () => {
  const {
    members,
    pagination,
    isLoading,
    error,
    filters,
    updateFilters,
    changePage,
    changePageSize,
    refetch,
  } = useMembers();

  const handleResetFilters = () => {
    updateFilters({
      search: '',
      riskLevel: 'all',
      condition: 'all',
      sdohFactor: 'all',
      community: 'all',
    });
  };

  const handleExportCSV = () => {
    const csvData = membersToCSVData(members as unknown as Record<string, unknown>[]);
    exportToCSV(csvData, 'SDOH_Nexus_Members_Directory');
  };

  return (
    <PageContainer>
      <PageHeader
        title="Members Directory"
        subtitle="Member-level health profiles enriched with community SDOH risk factors."
        actions={
          <Button variant="outline" size="sm" icon={<Download className="h-4 w-4" />} onClick={handleExportCSV}>
            Export Members CSV
          </Button>
        }
      />

      {/* Filter Controls */}
      <MemberFilters
        filters={filters}
        onFilterChange={updateFilters}
        onReset={handleResetFilters}
      />

      {/* Error State */}
      {error && <ErrorState onRetry={refetch} description={error} />}

      {/* Loading Skeleton */}
      {isLoading && !error && (
        <div className="bg-white rounded-xl border border-slate-200 overflow-hidden p-4">
          <table className="w-full">
            <tbody>
              {Array.from({ length: 5 }).map((_, i) => (
                <SkeletonTableRow key={i} cols={8} />
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Empty State */}
      {!isLoading && !error && members.length === 0 && (
        <EmptyState
          title="No members match your criteria"
          description="Try adjusting your risk level, condition, or search term filters."
          actionLabel="Reset Filters"
          onAction={handleResetFilters}
        />
      )}

      {/* Main Table */}
      {!isLoading && !error && members.length > 0 && (
        <MemberTable
          members={members}
          pagination={pagination}
          onPageChange={changePage}
          onPageSizeChange={changePageSize}
        />
      )}
    </PageContainer>
  );
};
